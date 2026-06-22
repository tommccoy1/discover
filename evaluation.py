
import logging
import math
from models import *

from torch.nn import functional as F

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Add an EOS token at the end of each sequence in a padded batch
def add_eos(target_seqs, target_lengths, pad_trg_left=False):
    if pad_trg_left:
        new_target_seqs = [[config.PAD_TOKEN] + seq for seq in target_seqs]

        for index, length in enumerate(target_lengths):
            new_target_seqs[index][-1*(length+1)] = config.EOS_TOKEN
    else:
        new_target_seqs = [seq + [config.PAD_TOKEN] for seq in target_seqs]

        for index, length in enumerate(target_lengths):
            new_target_seqs[index][length] = config.EOS_TOKEN

    return new_target_seqs
        
# Trim a sequence at the first occurrence of the EOS token
# Otherwise trim at first occurrence of padding
# Otherwise don't trim
def trim_at_eos(seq, pad_trg_left=False):
    if pad_trg_left:
        seq = seq[::-1]
        if config.EOS_TOKEN in seq:
            seq = seq[:seq.index(config.EOS_TOKEN) + 1]
        elif config.PAD_TOKEN in seq:
            seq = seq[:seq.index(config.PAD_TOKEN)]
        
        return seq[::-1]
    else:
        if config.EOS_TOKEN in seq:
            return seq[:seq.index(config.EOS_TOKEN) + 1]
        elif config.PAD_TOKEN in seq:
            return seq[:seq.index(config.PAD_TOKEN)] 
        else:
            return seq


def postprocess_llm_answer(answer, prefix_str_length, truncate_before_strs=None, truncate_after_strs=None, delete_strings=[], first_word=False):

    answer = " ".join(answer.split()[prefix_str_length:]).strip()
    answer = answer.replace("'", '"')

    for elt in delete_strings:
        answer = answer.replace(elt, "")

    # Take the string after truncate_before_str
    if truncate_before_strs is not None:
        for truncate_before_str in truncate_before_strs.split(","):
            if truncate_before_str in answer:
                answer = answer.split(truncate_before_str)[1].strip()

    # Take the string before truncate_after_strs
    if truncate_after_strs is not None:

        for truncate_after_str in truncate_after_strs.split(","):

            answer = answer.split(truncate_after_str)[0].strip()

    # Return only the first word
    if first_word:
        answer = answer.split()[0]

    return answer


# Functions for evaluation of seq2seq models and DISCOVER models
# If target_model is not None, this returns the proportion of examples
# for which model gives the same output as target_model
def evaluate(model, dataset, task_type="seq2seq", criterion=None, no_eos=False, tf_ratio=0.0, target_model=None, prnt=False, pad_trg_left=False, index2token=None, tokenizer=None, truncate_token=None, prefix_length=None, suffix_length=None, prefix_str_length=None, max_length=None, truncate_before_strs=None, truncate_after_strs=None, stop_early_index=None, delete_strings=[], first_word=False, l21_lambda_fillers=None, l21_lambda_roles=None, l21_lambda_fillers_ens=None, l21_lambda_roles_ens=None):
    
    dataset.reset()

    with torch.no_grad():
        model.eval()
        if target_model is not None:
            target_model.eval()

        count_correct = 0
        count_in_agreement = 0
        count_target_correct = 0
        total = 0

        total_loss = 0

        for batch_index, batch in enumerate(dataset):

            if stop_early_index is not None:
                if batch_index >= stop_early_index:
                    break

            if task_type == "seq2seq":

                # Determine the correct output
                if no_eos:
                    correct_output = batch["target_seq"]
                else:
                    correct_output = add_eos(batch["target_seq"], batch["target_lengths"], pad_trg_left=pad_trg_left)

                if target_model is not None:
                    target_output, target_log_probs = target_model(batch, tf_ratio=tf_ratio)
                else:
                    target_output = [None for _ in correct_output]

                # Get predictions on batch
                preds, log_probs = model(batch, tf_ratio=tf_ratio)

                # Check if each output in the batch is correct
                for index, (pred, correct, target) in enumerate(zip(preds, correct_output, target_output)):
                   
                    if no_eos:
                        if pad_trg_left:
                            correct = correct[::-1]
                            pred = pred[::-1]

                        correct = correct[:batch["target_lengths"][index]]
                        pred = pred[:batch["target_lengths"][index]]
                        if target is not None:
                            target = target[:batch["target_lengths"][index]]

                        if pad_trg_left:
                            correct = correct[::-1]
                            pred = pred[::-1]

                            if target is not None:
                                target = target[::-1]
                    
                    else:
                        correct = trim_at_eos(correct, pad_trg_left=pad_trg_left)
                        pred = trim_at_eos(pred, pad_trg_left=pad_trg_left)

                        if target is not None:
                            target = trim_at_eos(target, pad_trg_left=pad_trg_left)

                    if prnt and batch_index < 5:
                        if index2token is None:
                            print("correct", correct)
                            if target is not None:
                                print("target", target)
                            print("pred", pred)
                            print("")
                        else:
                            logging.info("correct: " + " ".join([index2token[x] for x in correct]))
                            if target is not None:
                                logging.info("target:  " + " ".join([index2token[x] for x in target]))
                            logging.info("pred:    " +  " ".join([index2token[x] for x in pred]))
                            logging.info("")

                    if pred == target:
                        count_in_agreement += 1

                    if pred == correct:
                        count_correct += 1

                    total += 1

                model_output = log_probs.transpose(0,1).transpose(1,2)
                correct_output = torch.LongTensor(correct_output).to(device=device)

            elif task_type == "encoding":
                _, model_output = model(batch)
                correct_output = batch["encoding"].to(device=device)
                total += len(correct_output)

            elif task_type == "encoding_seq":
                model_output, _ = model(batch)
                correct_output = batch["encoding"].to(device=device)
                total += len(correct_output)

            elif task_type == "encoding_ensemble":
                _, hidden_list = model(batch)

                if dataset.mean_vector_list is not None:
                    all_encodings_correct = [(inner_batch["encoding"].squeeze(0) - dataset.mean_vector_list[layer_index])/dataset.stddev_vector_list[layer_index] for layer_index, inner_batch in enumerate(batch)]
                else:
                    all_encodings_correct = [inner_batch["encoding"].squeeze(0) for layer_index, inner_batch in enumerate(batch)]
                all_encodings_pred = [hidden.squeeze(0) for hidden in hidden_list]

                correct_output = torch.cat(all_encodings_correct, dim=0)
                model_output = torch.cat(all_encodings_pred, dim=0)

                # The loss is averaged over the batch
                # But below loss is multiplied by len(correct_output), to
                # deal with some other cases where there is variable batch
                # size. So here we keep track of the total so that we
                # can re-divide by it.
                total += len(correct_output)

            elif task_type == "encoding_ensemble_acc":
                
                if batch_index >= 1000:
                    break
                
                _, hidden_list = model(batch)
                if dataset.mean_vector_list is not None:
                    hidden_list = [(hidden*dataset.stddev_vector_list[layer_index]) + dataset.mean_vector_list[layer_index] for layer_index, hidden in enumerate(hidden_list)]
                else:
                    hidden_list = [hidden for layer_index, hidden in enumerate(hidden_list)]

                llm_string = tokenizer.batch_decode([batch[0]["input_seq"][-1]], skip_special_tokens=False)[0]
                model_inputs = tokenizer([llm_string], return_tensors="pt").to(target_model.device)

                # We assume there's only one example in the batch (because
                # swapping accuracy only works in that case)
                correct_answer = batch[0]["answer"][0]

                m_outputs = target_model(**model_inputs, output_hidden_states=True, use_cache=True)
                m_hidden = m_outputs.hidden_states
                answer_hidden, _, hidden = generate_text_from_hidden(tokenizer, model_inputs, target_model, m_hidden, truncate_token=truncate_token, max_length=max_length)

                if suffix_length is not None:
                    hidden_modified = [x.squeeze(0)[:-1*suffix_length] for x in hidden]
                else:
                    hidden_modified = [x.squeeze(0)[:prefix_length] for x in hidden]
                hidden_list = [x.to(dtype=torch.bfloat16).squeeze(0) for x in hidden_list]
                hidden_combined = [torch.cat([hidden_modified[i], hidden_list[i]], 0).unsqueeze(0) for i in range(len(hidden_list))]

                answer_rec, _ = generate_text_from_hidden(tokenizer, model_inputs, target_model, hidden_combined, truncate_token=truncate_token, max_length=max_length)

                solution_hidden = postprocess_llm_answer(answer_hidden, prefix_str_length, truncate_before_strs=truncate_before_strs, truncate_after_strs=truncate_after_strs, delete_strings=delete_strings, first_word=first_word)
                solution_rec = postprocess_llm_answer(answer_rec, prefix_str_length, truncate_before_strs=truncate_before_strs, truncate_after_strs=truncate_after_strs, delete_strings=delete_strings, first_word=first_word)

                logging.info(solution_hidden)
                logging.info(solution_rec)
                logging.info(correct_answer)
                logging.info("")

                if solution_rec == correct_answer:
                    count_correct += 1
                if solution_rec == solution_hidden:
                    count_in_agreement += 1
                if solution_hidden == correct_answer:
                    count_target_correct += 1
                total += 1
            

            if criterion is not None:
                # Get the loss for the batch
                # Multiplied by the batch size because the criterion internally
                # averages over the batch size
                loss = criterion(model_output, correct_output)*len(correct_output)
                if l21_lambda_fillers is not None:
                    l21_norm_filler = torch.pow(torch.pow(model.filler_embedding.weight, 2).sum(dim=0), 0.5).abs().sum()
                    loss = loss + l21_lambda_fillers * l21_norm_filler
                if l21_lambda_roles is not None:
                    l21_norm_role = torch.pow(torch.pow(model.role_embedding.weight, 2).sum(dim=0), 0.5).abs().sum()
                    loss = loss + l21_lambda_fillers * l21_norm_role
                if l21_lambda_fillers_ens is not None:
                    tpe_index = 0
                    while hasattr(model, "tpe_" + str(tpe_index)):
                        l21_norm_filler = torch.pow(torch.pow(getattr(model,"tpe_" + str(tpe_index)).filler_embedding.weight, 2).sum(dim=0), 0.5).abs().sum()
                        loss = loss + l21_lambda_fillers_ens * l21_norm_filler
                        tpe_index += 1
                if l21_lambda_roles_ens is not None:
                    tpe_index = 0
                    while hasattr(model, "tpe_" + str(tpe_index)):
                        l21_norm_role = torch.pow(torch.pow(getattr(model,"tpe_" + str(tpe_index)).role_embedding.weight, 2).sum(dim=0), 0.5).abs().sum()
                        loss = loss + l21_lambda_roles_ens * l21_norm_role
                        tpe_index += 1
                
                total_loss += loss.item()

        # Average the loss and accuracy
        avg_loss = total_loss / total
        acc = count_correct*1.0 / total
        agreement = count_in_agreement*1.0 / total
        target_model_accuracy = count_target_correct*1.0 / total

        # Reset so that the dataset can be used again
        dataset.reset()

        results = {}
        results["loss"] = avg_loss
        results["accuracy"] = acc
        results["agreement"] = agreement
        results["target_model_accuracy"] = target_model_accuracy

        return results


# Not supported for when the encoding is a sequence of vectors (i.e., in Transformers)
def nearest_neighbor(model, dataset, all_batch_list):

    all_batches = []
    all_seqs = []
    for batch_list in all_batch_list:
        batch_list.reset()
        for batch in batch_list:
            all_batches.append(batch)
            for seq in batch["input_seq"]:
                all_seqs.append(seq)

    model.eval()

    count_correct = 0
    count_total = 0

    all_neighbor_embs = [x["encoding"] for x in all_batches]
    all_neighbor_matrix = torch.cat(all_neighbor_embs, 1).detach()

    dataset.reset()


    for index, batch in enumerate(dataset):

        _, model_output = model(batch)
        
        correct_seqs = batch["input_seq"]

        dists = -1*torch.sum(((model_output.transpose(0,1).detach() - all_neighbor_matrix)**2), dim=2)
        topv, topi = dists.topk(1)

        for index_in_batch, elt in enumerate(topi):
            correct_seq = correct_seqs[index_in_batch]
            nearest_neighbor = all_seqs[elt.item()]

            count_total += 1

            if nearest_neighbor == correct_seq:
                count_correct += 1

    acc = count_correct*1.0/count_total

    return acc


def one_minus_tvd(model, target_decoder, dataset, target_encoder=None, no_eos=False, pad_trg_left=False, encoding_is_seq=False):
    model.eval()
    target_decoder.eval()
    dataset.reset()

    count_total = 0
    total_tvd = 0

    if no_eos:
        eos_modifier = 0
    else:
        eos_modifier = 1

    for index, batch in enumerate(dataset):
        max_length = max(batch["target_lengths"])

        target_encoding = batch["encoding"].detach()
        pred_output, pred_hidden = model(batch) 
    
        pred_probs = torch.exp(target_decoder(batch, pred_output, pred_hidden, tf_ratio=1.0))

        if encoding_is_seq:
            target_probs = torch.exp(target_decoder(batch, target_encoding, None, tf_ratio=1.0))
        else:
            target_probs = torch.exp(target_decoder(batch, None, target_encoding, tf_ratio=1.0))

        for seq_position, elts_at_position in enumerate(pred_probs):
            for seq_index, _ in enumerate(elts_at_position):

                # We don't count padding
                if (not pad_trg_left and batch["target_lengths"][seq_index] + eos_modifier > seq_position) or (pad_trg_left and max_length - batch["target_lengths"][seq_index] <= seq_position):
                    tvd = 0.5*torch.sum(torch.abs(pred_probs[seq_position][seq_index].detach() - target_probs[seq_position][seq_index].detach()))
                    total_tvd += tvd
                    count_total += 1

    dataset.reset()

    tvd_average = (total_tvd*1.0/count_total).item()

    return 1 - tvd_average



def r_squared(model, dataset, encoding_is_seq=False):
    model.eval()
    dataset.reset()

    first = True
    count = 0
    for batch in dataset:
        
        correct_output = batch["encoding"].to(device=device).transpose(0,1)
        count += correct_output.shape[0]

        if first:
            total = torch.sum(correct_output.detach(), dim=0)
            first = False
        else:
            total = total + torch.sum(correct_output.detach(), dim=0)

    mean = total / count

    dataset.reset()

    first = True
    for batch in dataset:
        
        error_tot = torch.sum(torch.pow(batch["encoding"].to(device=device).transpose(0,1).detach() - mean, 2), dim=0)

        if encoding_is_seq:
            model_output, _ = model(batch)
        else:
            _, model_output = model(batch)
        
        error_reg = torch.sum(torch.pow(batch["encoding"].to(device=device).transpose(0,1).detach() - model_output.transpose(0,1).detach(), 2), dim=0)
        if first:
            sse_tot = error_tot
            sse_reg = error_reg
            first = False
        else:
            sse_tot = sse_tot + error_tot
            sse_reg = sse_reg + error_reg


    dataset.reset()

    r2 = 1 - torch.mean(sse_reg) / torch.mean(sse_tot)

    return r2.item()


















