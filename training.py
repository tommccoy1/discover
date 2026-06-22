
import logging
from random import shuffle
import math

import torch
import torch.nn as nn
from torch import optim

import config
from evaluation import *

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Functions for training models

# Training procedure:
#   - Evaluate on 'valid_set' after every 'eval_every' batches
#   - If the loss has not improved for 'patience' evals, then
#     decay the learning rate by dividing it in half, and reload
#     the model from its saved weights (which were saved at the model's
#     point of best performance so far)
#   - If there have been more than 'learning_rate_decay_patience'
#     of these decays, then halt training
#   - Otherwise, training halts after 'n_epochs' epochs
#   - By default the loss is used to determine early stopping, but you
#     can instead use accuracy by setting 'stopping_criterion' to "acc"
#   - Any time you improve on 'stopping_criterion', save the model weights
#     at weights/model_name.weights
# Options for 'task_type':
#   - seq2seq: Sequence to sequence task, with negative log likelihood loss
#     over the sequence of output tokens
#   - encoding: Encoding an input sequence, and trying to minimize the mean
#     squared error between the encoding and a reference encoding
def train(model=None, training_set=None, valid_set=None, n_epochs=100, patience=5, learning_rate_decay_patience=0, stopping_criterion="loss", eval_every=1000, eval_acc_every=None, valid_set_for_acc=None, target_model=None, model_name=None, lr=0.001, task_type="seq2seq", no_eos=False, get_padding_loss=False, weight_dir="weights/", save_encoder_only=False, pad_trg_left=False, tokenizer=None, truncate_token=None, prefix_length=None, suffix_length=None, prefix_str_length=None, max_length=None, truncate_before_strs=None, truncate_after_strs=None, valid_stop_early_index=None, valid_acc_stop_early_index=None, delete_strings=[], first_word=False, l21_lambda_fillers=None, l21_lambda_roles=None, l21_lambda_fillers_ens=None, l21_lambda_roles_ens=None, **kwargs):

    # Put model in training mode
    model.train()

    # For determining when to early stop
    best_valid_acc = -1
    best_valid_loss = math.inf
    checkpoints_since_improved = 0
    decays = 0
    done = False

    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    if task_type == "seq2seq":
        if get_padding_loss:
            criterion = nn.NLLLoss()
        else:
            # ignore_index is to ignore the zeroes that were added as padding
            # to handle variable-length sequences within the batch
            criterion = nn.NLLLoss(ignore_index=config.PAD_TOKEN)
    elif task_type == "encoding" or task_type == "encoding_seq" or task_type == "encoding_ensemble":
        criterion = nn.MSELoss()

    # Loop over batches
    index = 0
    done = False

    for epoch_index in range(n_epochs):

        if done:
            break

        training_set.reset()

        for batch_index, batch in enumerate(training_set):

            index += 1

            if task_type == "seq2seq":
                # Get the model's outputs
                preds, log_probs = model(batch, tf_ratio=1.0)

                # Determine what the correct output sequence should be
                if no_eos:
                    correct_output = torch.LongTensor(batch["target_seq"]).to(device=device)
                else:
                    correct_output = torch.LongTensor(add_eos(batch["target_seq"], batch["target_lengths"], pad_trg_left=pad_trg_left)).to(device=device)

                model_output = log_probs.transpose(0,1).transpose(1,2)
        
            elif task_type == "encoding":
                _, model_output = model(batch)
                correct_output = batch["encoding"]

            elif task_type == "encoding_seq":
                model_output, _ = model(batch)
                correct_output = batch["encoding"]

            elif task_type == "encoding_ensemble":
                _, hidden_list = model(batch)

                if training_set.mean_vector_list is not None:
                    all_encodings_correct = [(inner_batch["encoding"].squeeze(0) - training_set.mean_vector_list[layer_index])/training_set.stddev_vector_list[layer_index] for layer_index, inner_batch in enumerate(batch)]
                else:
                    all_encodings_correct = [inner_batch["encoding"].squeeze(0) for layer_index, inner_batch in enumerate(batch)]
                all_encodings_pred = [hidden.squeeze(0) for hidden in hidden_list]

                correct_output = torch.cat(all_encodings_correct, dim=0)
                model_output = torch.cat(all_encodings_pred, dim=0)

            # Backpropagate
            optimizer.zero_grad()
            loss = criterion(model_output, correct_output)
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
            
            loss.backward()
            optimizer.step()

            # Evaluate on the validation set
            if index % eval_every == 0:

                # Get the loss and accuracy on the validation set
                results = evaluate(model, valid_set, task_type=task_type, criterion=criterion, no_eos=no_eos, tf_ratio=1.0, pad_trg_left=pad_trg_left, stop_early_index=valid_stop_early_index, delete_strings=delete_strings, first_word=first_word, l21_lambda_fillers=l21_lambda_fillers, l21_lambda_roles=l21_lambda_roles, l21_lambda_fillers_ens=l21_lambda_fillers_ens, l21_lambda_roles_ens=l21_lambda_roles_ens)
                valid_acc = results["accuracy"]
                valid_loss = results["loss"]

                # Return to training mode
                model.train()
                logging.info("Epoch: " + str(epoch_index) +"\tValid acc: " + str(valid_acc) + "\tValid loss: " + str(valid_loss))

                # Determine whether to early stop; save model weights
                # if the model has improved since last saving
                if stopping_criterion == "acc":

                    if valid_acc > best_valid_acc:
                        best_valid_acc = valid_acc
                        checkpoints_since_improved = 0
                        if save_encoder_only:
                            torch.save(model.encoder.state_dict(), weight_dir + model_name + ".weights")
                        else:
                            torch.save(model.state_dict(), weight_dir + model_name + ".weights")
                    else:
                        checkpoints_since_improved += 1


                elif stopping_criterion == "loss":
                    if valid_loss < best_valid_loss:
                        best_valid_loss = valid_loss
                        checkpoints_since_improved = 0
                        if save_encoder_only:
                            torch.save(model.encoder.state_dict(), weight_dir + model_name + ".weights")
                        else:
                            torch.save(model.state_dict(), weight_dir + model_name + ".weights")
                    else:
                        checkpoints_since_improved += 1

                if checkpoints_since_improved >= patience:
                    decays += 1
                    if decays > learning_rate_decay_patience:
                        done = True
                        break

                    lr = lr / 2.0
                    logging.info("REDUCING LEARNING RATE TO " + str(lr))

                    # Return to best saved model
                    if save_encoder_only:
                        model.encoder.load_state_dict(torch.load(weight_dir + model_name + ".weights"))
                    else:
                        model.load_state_dict(torch.load(weight_dir + model_name + ".weights"))

                    optimizer = optim.Adam(model.parameters(), lr=lr)
                    checkpoints_since_improved = 0

            # Evaluate accuracy on the validation set
            if eval_acc_every is not None:
                if index % eval_acc_every == 0:
                    results = evaluate(model, valid_set_for_acc, target_model=target_model, task_type=task_type + "_acc", criterion=None, tokenizer=tokenizer, truncate_token=truncate_token, prefix_length=prefix_length, suffix_length=suffix_length, prefix_str_length=prefix_str_length, max_length=max_length, truncate_before_strs=truncate_before_strs, truncate_after_strs=truncate_after_strs, stop_early_index=valid_acc_stop_early_index, delete_strings=delete_strings, first_word=first_word, l21_lambda_fillers=l21_lambda_fillers, l21_lambda_roles=l21_lambda_roles, l21_lambda_fillers_ens=l21_lambda_fillers_ens, l21_lambda_roles_ens=l21_lambda_roles_ens)
                    valid_acc = results["accuracy"]
                    valid_agr = results["agreement"]
                    valid_target_acc = results["target_model_accuracy"]

                    logging.info("Target acc: " + str(valid_target_acc))
                    logging.info("Accuracy:   " + str(valid_acc))
                    logging.info("Agreement:  " + str(valid_agr))











