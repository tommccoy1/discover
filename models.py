
# Adapted from code at https://github.com/microsoft/discover

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import os
os.environ['HF_HOME'] = '.transformers/'

from transformers import DynamicCache

import random
import math

from role_assignment_functions import *
import config

# Definitions of all the seq2seq models and the TPDN
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


####################################################################
# Broad seq2seq class
####################################################################

class Seq2Seq(nn.Module):
    def __init__(self, architecture=None, vocab_size=None, n_roles=None, n_pairs=None, hidden_size=None, emb_size=None, role_emb_size=None, n_layers=1, dropout=0.1, max_length=30, seq2roles=None, seq2pairs=None, nonlinearity="ReLU", uniform_src_length=None, n_head=None, dim_feedforward=None, has_linear_layer=False, return_bindings=False, indices2tokens=None, tree_transformer=False, max_based_parsing=False, merge_left_parsing=False, 
            decoder_architecture=None, decoder_vocab_size=None, decoder_n_roles=None, decoder_hidden_size=None, decoder_emb_size=None, decoder_role_emb_size=None, decoder_n_layers=None, decoder_dropout=None, decoder_max_length=None, decoder_seq2roles=None, decoder_nonlinearity=None, uniform_trg_length=None, decoder_n_head=None, decoder_dim_feedforward=None, no_eos=False, bottleneck=False, decoder_has_linear_layer=None, decoder_indices2tokens=None, decoder_tree_transformer=False, decoder_not_tree_transformer=False, decoder_max_based_parsing=False, decoder_merge_left_parsing=False, decoder_min_based_parsing=False, decoder_merge_right_parsing=False, encoding_is_seq=None,
            encoder=None, decoder=None, **kwargs):
        super(Seq2Seq, self).__init__()

        # If the encoder and decoder differ in any hyperparameters,
        # then the basic hyperparameter name (e.g., 'vocab_size') will
        # be used for the encoder, while the one starting with 'decoder_'
        # (e.g., 'decoder_vocab_size') will be used for the decoder
        # If no 'decoder_' parameter is specified, we default to assuming
        # that the encoder and decoder have the same hyperparameters
        if decoder_architecture is None:
            decoder_architecture = architecture
        if decoder_vocab_size is None:
            decoder_vocab_size = vocab_size
        if decoder_n_roles is None:
            decoder_n_roles = n_roles
        if decoder_hidden_size is None:
            decoder_hidden_size = hidden_size
        if decoder_emb_size is None:
            decoder_emb_size = emb_size
        if decoder_role_emb_size is None:
            decoder_role_emb_size = role_emb_size
        if decoder_n_layers is None:
            decoder_n_layers = n_layers
        if decoder_dropout is None:
            decoder_dropout = dropout
        if decoder_max_length is None:
            decoder_max_length = max_length
        if decoder_seq2roles is None:
            decoder_seq2roles = seq2roles
        if decoder_nonlinearity is None:
            decoder_nonlinearity = nonlinearity
        if uniform_trg_length is None:
            uniform_trg_length = uniform_src_length
        if decoder_n_head is None:
            decoder_n_head = n_head
        if decoder_dim_feedforward is None:
            decoder_dim_feedforward = dim_feedforward
        if decoder_has_linear_layer is None:
            decoder_has_linear_layer = has_linear_layer
        if decoder_indices2tokens is None:
            decoder_indices2tokens = indices2tokens
        if decoder_tree_transformer == False:
            if decoder_not_tree_transformer == False:
                decoder_tree_transformer = tree_transformer
            else:
                decoder_tree_transformer = False
        if decoder_max_based_parsing == False and decoder_min_based_parsing == False:
            decoder_max_based_parsing = max_based_parsing
        if decoder_merge_left_parsing == False and decoder_merge_right_parsing == False:
            decoder_merge_left_parsing = merge_left_parsing


        if encoder is not None:
            # Load a preexisting encoder
            self.encoder = encoder
        else:
            # Create a new encoder
            if architecture in ["SRN", "GRU", "LSTM"]:
                self.encoder = EncoderRNN(vocab_size=vocab_size, hidden_size=hidden_size, recurrent_unit=architecture, emb_size=emb_size, n_layers=n_layers, dropout=dropout)
            elif architecture == "MLP":
                self.encoder = EncoderMLP(vocab_size=vocab_size, hidden_size=hidden_size, emb_size=emb_size, nonlinearity=nonlinearity, n_layers=n_layers, dropout=dropout, uniform_src_length=uniform_src_length)
            elif architecture == "Transformer":
                self.encoder = EncoderTransformer(vocab_size=vocab_size, hidden_size=hidden_size, n_layers=n_layers, dropout=dropout, n_head=n_head, dim_feedforward=dim_feedforward, tree=tree_transformer, max_based_parsing=max_based_parsing, merge_left_parsing=merge_left_parsing, indices2tokens=indices2tokens)
            elif architecture == "Tree":
                self.encoder = EncoderTreeRNN(vocab_size=vocab_size, hidden_size=hidden_size, dropout=dropout, max_based_parsing=max_based_parsing, merge_left_parsing=merge_left_parsing, indices2tokens=indices2tokens)
            elif architecture == "TPR":
                self.encoder = TensorProductEncoder(hidden_size=hidden_size, n_fillers=vocab_size, n_roles=n_roles, filler_dim=emb_size, role_dim=role_emb_size, seq2roles=seq2roles, has_linear_layer=has_linear_layer, return_bindings=return_bindings)
            elif architecture == "AtomicPair":
                self.encoder = AtomicPairEncoder(hidden_size=hidden_size, n_pairs=n_pairs, pair_dim=emb_size, has_linear_layer=has_linear_layer, seq2pairs=seq2pairs)
            else:
                raise RuntimeError("Unknown encoder architecture: " + architecture)

        if decoder is not None:
            # Load a preexisting decoder
            self.decoder = decoder
        else:
            # Create a new decoder
            if decoder_architecture in ["SRN", "GRU", "LSTM"]:
                self.decoder = DecoderRNN(vocab_size=decoder_vocab_size, hidden_size=decoder_hidden_size, recurrent_unit=decoder_architecture, emb_size=decoder_emb_size, n_layers=decoder_n_layers, dropout=decoder_dropout, max_length=decoder_max_length, no_eos=no_eos)
            elif decoder_architecture == "MLP":
                self.decoder = DecoderMLP(vocab_size=decoder_vocab_size, hidden_size=decoder_hidden_size, nonlinearity=decoder_nonlinearity, n_layers=decoder_n_layers, dropout=decoder_dropout, uniform_trg_length=uniform_trg_length, no_eos=no_eos)
            elif decoder_architecture == "Transformer":
                self.decoder = DecoderTransformer(vocab_size=decoder_vocab_size, hidden_size=decoder_hidden_size, n_layers=decoder_n_layers, dropout=decoder_dropout, n_head=decoder_n_head, dim_feedforward=decoder_dim_feedforward, max_length=decoder_max_length, bottleneck=bottleneck, no_eos=no_eos, tree=decoder_tree_transformer, max_based_parsing=decoder_max_based_parsing, merge_left_parsing=decoder_merge_left_parsing, indices2tokens=decoder_indices2tokens)
            elif decoder_architecture == "Tree":
                self.decoder = DecoderTreeRNN(vocab_size=vocab_size, hidden_size=hidden_size, dropout=decoder_dropout, max_based_parsing=decoder_max_based_parsing, merge_left_parsing=decoder_merge_left_parsing, indices2tokens=decoder_indices2tokens)
            elif decoder_architecture == "TPR":
                self.decoder = TensorProductDecoder(hidden_size=decoder_hidden_size, n_fillers=decoder_vocab_size, n_roles=decoder_n_roles, filler_dim=decoder_emb_size, role_dim=decoder_role_emb_size, seq2roles=decoder_seq2roles, has_linear_layer=decoder_has_linear_layer, encoding_is_seq=encoding_is_seq)
            else:
                raise RuntimeError("Unknown decoder architecture: " + decoder_architecture)

    def forward(self, batch, tf_ratio=0.0):

        # Encode
        output, hidden = self.encoder(batch)

        # Decode
        log_probs = self.decoder(batch, output, hidden, tf_ratio=tf_ratio)
        topv, topi = log_probs.transpose(0,1).topk(1)
        preds = topi.squeeze(2).tolist()

        # preds is a list of shape (batch_size, max_target_seq_length)
        # probs are shape (max_target_seq_length, batch_size, vocab_size)
        return preds, log_probs



####################################################################
# MLP architectures
####################################################################



# Encoder MLP
class EncoderMLP(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, emb_size=None, nonlinearity="ReLU", n_layers=1, dropout=0.0, uniform_src_length=6):
        super(EncoderMLP, self).__init__()

        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.max_length = uniform_src_length

        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        if emb_size is None:
            self.emb_size = hidden_size
        else:
            self.emb_size = emb_size
        
        self.embedding = nn.Embedding(self.vocab_size, self.emb_size)


        # We have to use this setattr() approach to defining the
        # model's layers so that they will all be included under
        # model.parameters() when we pass that to the optimizer 
        layer_index = 0
        setattr(self, "wa_" + str(layer_index), nn.Linear(self.emb_size*self.max_length, self.hidden_size))
        setattr(self, "wb_" + str(layer_index), nn.Linear(self.hidden_size, self.hidden_size))

        for i in range(n_layers-1):
            layer_index += 1
            setattr(self, "wa_" + str(layer_index), nn.Linear(self.hidden_size, self.hidden_size))
            setattr(self, "wb_" + str(layer_index), nn.Linear(self.hidden_size, self.hidden_size))

        if nonlinearity == "ReLU":
            self.nonlinearity = nn.ReLU()
        elif nonlinearity == "sigmoid":
            self.nonlinearity = nn.Sigmoid()
        elif nonlinearity == "tanh":
            self.nonlinearity = nn.Tanh()


    def forward(self, batch):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length). 
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]
        input_seq_lengths = batch["input_lengths"]

        # shape (seq_length, batch_size)
        input_seq = torch.LongTensor(input_seq).transpose(0,1).to(device=device) 

        hiddens = []

        # Embed input sequences
        # shape (seq_length, batch_size, emb_size)
        emb = self.embedding(input_seq)
        emb = self.dropout(emb)
        
        hidden = emb.transpose(0,1).reshape(-1,1,self.emb_size*self.max_length).transpose(0,1)
        hiddens.append(hidden)

        for layer_index in range(self.n_layers):
            hidden_orig = hidden
            hidden = getattr(self,"wa_" + str(layer_index))(hidden)
            hidden = self.nonlinearity(hidden)
            
            if layer_index != 0:
                # We include a residual connection
                hidden = getattr(self,"wb_" + str(layer_index))(self.dropout(hidden)) + hidden_orig
            
            hiddens.append(hidden)
       
        # hiddens is shape (n_layers, batch_size, hidden_size)
        #     hiddens[-1] is the same as hidden  
        # hidden is shape (1, batch_size, hidden_size)
        return hiddens, hidden


# Decoder MLP
class DecoderMLP(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, nonlinearity="ReLU", n_layers=1, dropout=0.0, uniform_trg_length=6, no_eos=True):
        super(DecoderMLP, self).__init__()

        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.max_length = uniform_trg_length
        self.vocab_size = vocab_size

        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)
        
        self.no_eos = no_eos
        if not self.no_eos:
            self.max_length = self.max_length + 1

        # We have to use this setattr() approach to defining the
        # model's layers so that they will all be included under
        # model.parameters() when we pass that to the optimizer 
        layer_index = 0
        for i in range(n_layers-1):
            setattr(self, "wa_" + str(layer_index), nn.Linear(self.hidden_size, self.hidden_size))
            setattr(self, "wb_" + str(layer_index), nn.Linear(self.hidden_size, self.hidden_size))
            layer_index += 1

        setattr(self, "wa_" + str(layer_index), nn.Linear(self.hidden_size, self.vocab_size*self.max_length))

        if nonlinearity == "ReLU":
            self.nonlinearity = nn.ReLU()
        elif nonlinearity == "sigmoid":
            self.nonlinearity = nn.Sigmoid()
        elif nonlinearity == "tanh":
            self.nonlinearity = nn.Tanh()


    # Perform the full forward pass
    def forward(self, batch, output, hidden, tf_ratio=0.0):

        for layer_index in range(self.n_layers-1):
            hidden_orig = hidden
            hidden = getattr(self,"wa_" + str(layer_index))(hidden)
            hidden = self.nonlinearity(hidden)
            hidden = self.dropout(hidden)

            # We include a residual connection
            hidden = getattr(self,"wb_" + str(layer_index))(hidden) + hidden_orig
        
        hidden = getattr(self,"wa_" + str(self.n_layers-1))(hidden)
        hidden = hidden.transpose(0,1).reshape(-1, self.max_length, self.vocab_size).transpose(0,1)
        decoder_outputs = F.log_softmax(hidden, dim=2)
        
        # shape (max_target_seq_length, batch_size, vocab_size)
        return decoder_outputs





####################################################################
# RNN architectures
####################################################################


# Encoder RNN
class EncoderRNN(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, recurrent_unit=None, emb_size=None, n_layers=1, dropout=0.0):
        super(EncoderRNN, self).__init__()

        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.recurrent_unit = recurrent_unit
        
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        if emb_size is None:
            self.emb_size = hidden_size
        else:
            self.emb_size = emb_size


        self.embedding = nn.Embedding(self.vocab_size, self.emb_size)
        
        if recurrent_unit == "SRN":
            self.rnn = nn.RNN(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)
        elif recurrent_unit == "GRU":
            self.rnn = nn.GRU(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)
        elif recurrent_unit == "LSTM":
            self.rnn = nn.LSTM(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)
        else:
            raise RuntimeError("Unknown recurrent unit: " + recurrent_unit)

    # Creates the initial hidden state
    def init_hidden(self, batch_size):
        if self.recurrent_unit == "SRN" or self.recurrent_unit == "GRU":
            hidden = torch.zeros(self.n_layers, batch_size, self.hidden_size).to(device=device)
        elif self.recurrent_unit == "LSTM":
            hidden = (torch.zeros(self.n_layers, batch_size, self.hidden_size).to(device=device), torch.zeros(self.n_layers, batch_size, self.hidden_size).to(device=device))

        return hidden


    # For succesively generating each new output and hidden layer
    def forward(self, batch):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length). 
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]
        input_seq_lengths = batch["input_lengths"]

        # shape (seq_length, batch_size)
        input_seq = torch.LongTensor(input_seq).transpose(0,1).to(device=device) 

        batch_size = input_seq.shape[1]
        hidden = self.init_hidden(batch_size)

        # Embed input sequences
        # shape (seq_length, batch_size, emb_size)
        emb = self.embedding(input_seq)
        emb = self.dropout(emb)

        # Pack the padded inputs
        emb = nn.utils.rnn.pack_padded_sequence(emb, input_seq_lengths, enforce_sorted=False)

        # Pass through RNN
        output, hidden = self.rnn(emb, hidden)
        
        # Undo the packing
        output, _ = torch.nn.utils.rnn.pad_packed_sequence(output)


        # output is shape (max_input_seq_length, batch_size, hidden_size)
        #     output[i] corresponds to input_seq[i]  
        # hidden is shape (n_layers, batch_size, hidden_size)
        #     hidden[-1] is the hidden state for the top layer (closest to the output)
        return output, hidden


# Decoder RNN
class DecoderRNN(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, recurrent_unit=None, emb_size=None, n_layers=1, dropout=0.0, max_length=30, no_eos=False):
        super(DecoderRNN, self).__init__()

        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.max_length = max_length
        self.recurrent_unit = recurrent_unit
        self.vocab_size = vocab_size

        if emb_size is None:
            self.emb_size = hidden_size
        else:
            self.emb_size = emb_size
       
        self.embedding = nn.Embedding(self.vocab_size, self.emb_size)
        
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)
        
        if recurrent_unit == "SRN":
            self.rnn = nn.RNN(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)
        elif recurrent_unit == "GRU":
            self.rnn = nn.GRU(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)
        elif recurrent_unit == "LSTM":
            self.rnn = nn.LSTM(self.emb_size, self.hidden_size, num_layers=self.n_layers, dropout=self.dropoutp)

        self.out = nn.Linear(self.hidden_size, self.vocab_size)

        # If True, the model does not have to predict an EOS token.
        # Instead, we stop it at the correct point.
        self.no_eos = no_eos

    # Perform the full forward pass
    def forward(self, batch, output, hidden, tf_ratio=0.0):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # target_seq is a list of shape = (batch_size, max_seq_length).
        # target_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # target_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]
        target_seq = batch["target_seq"]
        input_seq_lengths = batch["input_lengths"]
        target_seq_lengths = batch["target_lengths"]
 
        # shape (seq_length, batch_size)
        input_seq = torch.LongTensor(input_seq).transpose(0,1).to(device=device)

        # Whether to use teacher forcing
        use_tf = True if random.random() < tf_ratio else False

        if use_tf:
            # Add SOS tokens
            if self.no_eos:
                target_seq = [[config.SOS_TOKEN] + seq[:-1] for seq in target_seq]
            else:
                target_seq = [[config.SOS_TOKEN] + seq for seq in target_seq]
                target_seq_lengths = [length + 1 for length in target_seq_lengths]

            # shape (seq_length, batch_size)
            target_seq = torch.LongTensor(target_seq).transpose(0,1).to(device=device)

            # Embed target sequences (which act as
            # inputs when using teacher forcing)
            emb = self.embedding(target_seq)
            emb = self.dropout(emb)

            # Pack the padded inputs
            emb = nn.utils.rnn.pack_padded_sequence(emb, target_seq_lengths, enforce_sorted=False)

            # Pass through RNN
            output, hidden = self.rnn(emb, hidden)
    
            # Undo the packing
            output, _ = torch.nn.utils.rnn.pad_packed_sequence(output)

            # Convert logits to log probabilities
            decoder_outputs = F.log_softmax(self.out(output), dim=2)

        else:
            if not self.training and not self.no_eos:
                # If we aren't telling the model how long the output should be
                output_length = self.max_length
            else:
                # shape (seq_length, batch_size)
                target_seq = torch.LongTensor(target_seq).transpose(0,1).to(device=device)
                output_length = target_seq.shape[0]

            batch_size = input_seq.shape[1]
            decoder_input = torch.LongTensor([config.SOS_TOKEN] * batch_size).to(device=device)
            decoder_outputs = []

            # Keeps track of whether we have generated an EOS token for
            # every sequence in the batch. If so, we can stop decoding.
            finished = torch.BoolTensor([False] * batch_size).to(device=device)
            
            for di in range(output_length):
                # Embed the input (just one token)
                emb = self.embedding(decoder_input).unsqueeze(0)
                emb = self.dropout(emb)

                # Pass this token through the RNN
                output, hidden = self.rnn(emb, hidden)

                # Get the log probabilities
                output = F.log_softmax(self.out(output[0]), dim=1)
                decoder_outputs.append(output.unsqueeze(0)) 

                # Determine what the predicted output is to serve as
                # the input at the next timestep
                topv, topi = output.data.topk(1)
                decoder_input = topi.view(-1).to(device=device)

                # Update the list of which sequences have had an EOS
                # token generated
                now_finished = decoder_input == config.EOS_TOKEN
                finished[now_finished] = True

                if all(finished) and not self.training:
                    break
                
            decoder_outputs = torch.cat(decoder_outputs, 0)
        
        # shape (max_target_seq_length, batch_size, vocab_size)
        return decoder_outputs





####################################################################
# Transformer architectures
####################################################################


# From official PyTorch implementation
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x


class TreePositionalEncoding(nn.Module):
    def __init__(self, hidden_size):
        super(TreePositionalEncoding, self).__init__()

        self.hidden_size = hidden_size

    def forward(self, lr_role):
        dim = self.hidden_size // 4
        reps = 4

        lr_seq = list(lr_role)

        emb = []
        for elt in lr_seq:
            if elt == "L":
                emb = [1,0] + emb
            else:
                emb = [0,1] + emb

        if len(emb) > dim:
            emb = emb[:dim]
        else:
            for _ in range(dim - len(emb)):
                emb.append(0)

        final_emb = []
        for _ in range(reps):
            final_emb = final_emb + emb[:]

        return final_emb

# Transformer Encoder
class EncoderTransformer(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, n_layers=1, dropout=0.0, n_head=4, dim_feedforward=None, tree=False, max_based_parsing=False, merge_left_parsing=False, indices2tokens=None):
        super(EncoderTransformer, self).__init__()

        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.n_head = n_head
        self.dim_feedforward = dim_feedforward
        
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_size, nhead=self.n_head, dim_feedforward=dim_feedforward)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers, enable_nested_tensor=False)

        self.indices2tokens = indices2tokens
        self.tree = tree
        self.max_based_parsing = max_based_parsing
        self.merge_left_parsing = merge_left_parsing

        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        if self.tree:
            self.positional_encoder = TreePositionalEncoding(self.hidden_size)
        else:
            self.positional_encoder = PositionalEncoding(self.hidden_size)
        
        # Used to keep track of sequences we've parsed before,
        # so we don't re-parse them every epoch
        self.parse_dict = {}

    # For succesively generating each new output and hidden layer
    def forward(self, batch):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length). 
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]
        input_seq_lengths = batch["input_lengths"]

        # shape (seq_length, batch_size)
        input_seq = torch.LongTensor(input_seq).transpose(0,1).to(device=device) 
        
        # Specifies which values should be ignored by the attention
        # because they are padding tokens
        src_key_padding_mask = (input_seq == config.PAD_TOKEN).transpose(0,1)

        # Embed input sequences
        # shape (seq_length, batch_size, hidden_size)
        emb = self.embedding(input_seq)

        if self.tree:
            pos_encoding = []
            for index, seq in enumerate(input_seq.transpose(0,1)):
                this_seq_pos_encoding = []
                seq_tokens = [self.indices2tokens[x.item()] for x in seq[:input_seq_lengths[index]]]

                if tuple(seq_tokens) in self.parse_dict:
                    tree = self.parse_dict[tuple(seq_tokens)]
                else:
                    tree = parse_letters(seq_tokens, max_based=self.max_based_parsing, merge_left=self.merge_left_parsing)
                    self.parse_dict[tuple(seq_tokens)] = tree

                tree_positions = tree_to_lr_roles(tree) + ["" for _ in seq[input_seq_lengths[index]:]]
                for tree_position in tree_positions:
                    this_seq_pos_encoding.append(self.positional_encoder(tree_position))

                pos_encoding.append(this_seq_pos_encoding)

            emb = emb + torch.FloatTensor(pos_encoding).transpose(0,1)

        else:
            emb = self.positional_encoder(emb)
        
        emb = self.dropout(emb)

        memory = self.transformer_encoder(emb, src_key_padding_mask=src_key_padding_mask)

        # memory is shape (seq_length, batch_size, hidden_size)
        return memory, memory[0].unsqueeze(0)


# Transformer Decoder
class DecoderTransformer(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, n_layers=1, dropout=0.0, n_head=4, dim_feedforward=None, max_length=None, bottleneck=False, no_eos=False, tree=False, max_based_parsing=False, merge_left_parsing=False, indices2tokens=None):
        super(DecoderTransformer, self).__init__()

        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.n_head = n_head
        self.dim_feedforward = dim_feedforward
        self.max_length = max_length
        self.bottleneck = bottleneck
        
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        decoder_layer = nn.TransformerDecoderLayer(d_model=self.hidden_size, nhead=self.n_head, dim_feedforward=dim_feedforward)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.n_layers)

        self.out = nn.Linear(self.hidden_size, self.vocab_size)

        # If True, the model does not have to predict an EOS token.
        # Instead, we stop it at the correct point.
        self.no_eos = no_eos

        self.indices2tokens = indices2tokens

        self.tree = tree
        self.max_based_parsing = max_based_parsing
        self.merge_left_parsing = merge_left_parsing

        # Used to keep track of sequences we've parsed before,
        # so we don't re-parse them every epoch
        self.parse_dict = {}

        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
        if self.tree:
            self.positional_encoder = TreePositionalEncoding(self.hidden_size)
        else:
            self.positional_encoder = PositionalEncoding(self.hidden_size)
        
    # For succesively generating each new output and hidden layer
    def forward(self, batch, memory, output, tf_ratio=0.0):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length). 
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]
        target_seq = batch["target_seq"]
        input_seq_lengths = batch["input_lengths"]
        target_seq_lengths = batch["target_lengths"]

        # shape (seq_length, batch_size)
        input_seq = torch.LongTensor(input_seq).transpose(0,1).to(device=device)

        # Specifies which values in the memory should be ignored by the attention
        # because they are padding tokens
        if self.bottleneck:
            # Only looking at the first token of the input. Previously done via an
            # attention mask, but that doesn't work when swapping in a TPE encoder
            memory = output
            memory_key_padding_mask = None

        else:
            # Attend to all input elements
            memory_key_padding_mask = (input_seq == config.PAD_TOKEN).transpose(0,1)

        # Whether to use teacher forcing
        use_tf = True if random.random() < tf_ratio else False

        if use_tf:
            # Add SOS tokens
            if self.no_eos:
                # For parsing, we need to keep the full sequence: removing the final
                # token might modify the rest of the parse
                target_seq_for_parsing = [[config.SOS_TOKEN] + seq for seq in target_seq]
                target_seq_for_parsing = torch.LongTensor(target_seq_for_parsing).transpose(0,1).to(device=device)

                # But, as an input to the model, we remove the last element, since
                # the inputs are shifted over by one relative to the outputs (so the
                # last output never serves as an input)
                target_seq = [[config.SOS_TOKEN] + seq[:-1] for seq in target_seq]
            else:
                target_seq = [[config.SOS_TOKEN] + seq for seq in target_seq]
                target_seq_lengths = [length + 1 for length in target_seq_lengths]

            # shape (seq_length, batch_size)
            target_seq = torch.LongTensor(target_seq).transpose(0,1).to(device=device)

            # Specifies which values in the target should be ignored by the attention
            # because they are padding tokens
            tgt_key_padding_mask = (target_seq == config.PAD_TOKEN).transpose(0,1)

            # This mask ensures that each word only attends to words on its left
            tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(tgt_key_padding_mask.shape[1]).to(device=device).bool()

            # Embed target sequences (which act as
            # inputs when using teacher forcing)
            emb = self.embedding(target_seq)

            # We assume there is no EOS if it's a tree
            if self.tree:
                pos_encoding = []
                for index, seq in enumerate(target_seq_for_parsing[1:].transpose(0,1)):
                    this_seq_pos_encoding = []
                    seq_tokens = [self.indices2tokens[x.item()] for x in seq[:target_seq_lengths[index]]]

                    if tuple(seq_tokens) in self.parse_dict:
                        tree = self.parse_dict[tuple(seq_tokens)]
                    else:
                        tree = parse_letters(seq_tokens, max_based=self.max_based_parsing, merge_left=self.merge_left_parsing)
                        self.parse_dict[tuple(seq_tokens)] = tree

                    # We assume that the EOS token is at a root node
                    tree_positions = tree_to_lr_roles(tree) + [""] + ["" for _ in seq[target_seq_lengths[index]:]]
                    for tree_position in tree_positions:
                        this_seq_pos_encoding.append(self.positional_encoder(tree_position))

                    pos_encoding.append(this_seq_pos_encoding)

                emb = emb + torch.FloatTensor(pos_encoding).transpose(0,1)

            else:
                emb = self.positional_encoder(emb)

            emb = self.dropout(emb)

            output = self.transformer_decoder(emb, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask)

            output = F.log_softmax(self.out(output), dim=2)

        else:
            if not self.training and not self.no_eos:
                # If we aren't telling the model how long the output should be
                output_length = self.max_length
            else:
                # shape (seq_length, batch_size)
                target_seq = torch.LongTensor(target_seq).transpose(0,1).to(device=device)
                output_length = target_seq.shape[0]

            batch_size = input_seq.shape[1]
            decoder_input_list = [[config.SOS_TOKEN]] * batch_size
            decoder_outputs = []

            # Keeps track of whether we have generated an EOS token for
            # every sequence in the batch. If so, we can stop decoding.
            finished = torch.BoolTensor([False] * batch_size).to(device=device)

            for di in range(output_length):
                decoder_input = torch.LongTensor(decoder_input_list).to(device=device)
                
                # Specifies which values in the target should be ignored by the attention
                # because they are padding tokens
                tgt_key_padding_mask = (decoder_input == config.PAD_TOKEN)

                # This mask ensures that each word only attends to words on its left
                tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(tgt_key_padding_mask.shape[1]).to(device=device).bool()
                
                # Embed the input (the SOS token plus the whole prefix decoded so far)
                emb = self.embedding(decoder_input).transpose(0,1)

                if self.tree:
                    pos_encoding = []
                    for index, seq in enumerate(target_seq.transpose(0,1)):
                        this_seq_pos_encoding = []
                        seq_tokens = [self.indices2tokens[x.item()] for x in seq[:target_seq_lengths[index]]]

                        if tuple(seq_tokens) in self.parse_dict:
                            tree = self.parse_dict[tuple(seq_tokens)]
                        else:
                            tree = parse_letters(seq_tokens, max_based=self.max_based_parsing, merge_left=self.merge_left_parsing)
                            self.parse_dict[tuple(seq_tokens)] = tree

                        # We assume that the EOS token is at a root node
                        tree_positions = tree_to_lr_roles(tree) + [""] + ["" for _ in seq[target_seq_lengths[index]:]]
                        for tree_position in tree_positions:
                            this_seq_pos_encoding.append(self.positional_encoder(tree_position))

                        pos_encoding.append(this_seq_pos_encoding)

                    emb = emb + torch.FloatTensor(pos_encoding).transpose(0,1)[:di+1]

                else:
                    emb = self.positional_encoder(emb)

                emb = self.dropout(emb)

                output = self.transformer_decoder(emb, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask)

                # Get the log probabilities
                output = F.log_softmax(self.out(output[-1]), dim=1)
                decoder_outputs.append(output.unsqueeze(0))

                # Determine what the predicted output is, to serve as
                # the input at the next timestep
                topv, topi = output.data.topk(1)
                next_input = topi.view(-1).tolist()
                decoder_input_list = [decoder_input_list[index] + [next_input[index]] for index in range(len(decoder_input_list))]

                # Update the list of which sequences have had an EOS
                # token generated
                now_finished = next_input == config.EOS_TOKEN
                finished[now_finished] = True

                if all(finished) and not self.training:
                    break

            decoder_outputs = torch.cat(decoder_outputs, 0)
            output = decoder_outputs

        # shape (max_target_seq_length, batch_size, vocab_size)
        return output




####################################################################
# Tree RNN architectures
####################################################################

class EncoderTreeRNN(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, dropout=0.0, max_based_parsing=False, merge_left_parsing=False, indices2tokens=None):
        super(EncoderTreeRNN, self).__init__()

        self.indices2tokens = indices2tokens

        self.max_based_parsing = max_based_parsing
        self.merge_left_parsing = merge_left_parsing

        # Used to keep track of sequences we've parsed before,
        # so we don't re-parse them every epoch
        self.parse_dict = {}

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        # The embedding size is the hidden size
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)

        self.u_rll = nn.Linear(hidden_size, hidden_size)
        self.u_rlr = nn.Linear(hidden_size, hidden_size)
        self.u_rrl = nn.Linear(hidden_size, hidden_size)
        self.u_rrr = nn.Linear(hidden_size, hidden_size)
        self.u_zll = nn.Linear(hidden_size, hidden_size)
        self.u_zlr = nn.Linear(hidden_size, hidden_size)
        self.u_zrl = nn.Linear(hidden_size, hidden_size)
        self.u_zrr = nn.Linear(hidden_size, hidden_size)
        self.u_zl = nn.Linear(hidden_size, hidden_size)
        self.u_zr = nn.Linear(hidden_size, hidden_size)
        self.u_hl = nn.Linear(hidden_size, hidden_size)
        self.u_hr = nn.Linear(hidden_size, hidden_size)


    def tree_gru(self, hidden_left, hidden_right):

        # Based on the equations from Section 3.2 of Chen et al. (2017)
        # https://aclanthology.org/P17-1177.pdf
        # Chen et al. (2017) include bias terms in several of their equations.
        # The bias terms are not shown below because the linear layers 
        # in PyTorch automatically include a bias term.
        r_tl = nn.Sigmoid()(self.u_rll(hidden_left) + self.u_rlr(hidden_right))
        r_tr = nn.Sigmoid()(self.u_rrl(hidden_left) + self.u_rrr(hidden_right))
        z_tl = nn.Sigmoid()(self.u_zll(hidden_left) + self.u_zlr(hidden_right))
        z_tr = nn.Sigmoid()(self.u_zrl(hidden_left) + self.u_zrr(hidden_right))
        z_t = nn.Sigmoid()(self.u_zl(hidden_left) + self.u_zr(hidden_right))
        h_tilde = F.tanh(self.u_hl(r_tl * hidden_left) + self.u_hr(r_tr * hidden_right))
        h_t = z_tl * hidden_left + z_tr * hidden_right + z_t * h_tilde

        return h_t

    # No batch size is included, because the only allowed batch size is 1
    def init_hidden(self):
        return torch.zeros(1,1,self.hidden_size).to(device=device)

    def forward(self, batch):
        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length).
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        input_seq = batch["input_seq"]

        seq = input_seq[0]
        seq_tokens = [self.indices2tokens[x] for x in seq]

        if tuple(seq_tokens) in self.parse_dict:
            tree = self.parse_dict[tuple(seq_tokens)]
        else:
            tree = parse_letters(seq_tokens, max_based=self.max_based_parsing, merge_left=self.merge_left_parsing)
            self.parse_dict[tuple(seq_tokens)] = tree

        leaf_nodes = []
        for elt in seq:
            leaf_nodes.append(self.dropout(self.embedding(torch.LongTensor([elt]).to(device=device)).unsqueeze(0)))

        current_level = leaf_nodes
        for level in tree:
            next_level = []

            for node in level:
                if len(node) == 1:
                    next_level.append(current_level[node[0]])
                    continue
                left = node[0]
                right = node[1]

                hidden = self.tree_gru(current_level[left], current_level[right])

                next_level.append(hidden)

            current_level = next_level

        final_output = current_level[0][0].unsqueeze(0).transpose(0,1)

        return None, final_output


class DecoderTreeRNN(nn.Module):
    def __init__(self, vocab_size=None, hidden_size=None, dropout=0.0, max_based_parsing=False, merge_left_parsing=False, indices2tokens=None):
        super(DecoderTreeRNN, self).__init__()

        self.indices2tokens = indices2tokens

        self.max_based_parsing = max_based_parsing
        self.merge_left_parsing = merge_left_parsing

        # Used to keep track of sequences we've parsed before,
        # so we don't re-parse them every epoch
        self.parse_dict = {}

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.dropoutp = dropout
        self.dropout = nn.Dropout(self.dropoutp)

        self.out = nn.Linear(self.hidden_size, self.vocab_size)
        self.left_child = nn.GRU(hidden_size, hidden_size)
        self.right_child = nn.GRU(hidden_size, hidden_size)
    
    def forward(self, batch, output, hidden, tf_ratio=0.0):
        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # target_seq is a list of shape = (batch_size, max_seq_length).
        # target_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # target_seq is already formatted as numerical indices for the tokens
        # seq_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        target_seq = batch["target_seq"]

        seq = target_seq[0]
        seq_tokens = [self.indices2tokens[x] for x in seq]

        if tuple(seq_tokens) in self.parse_dict:
            tree = self.parse_dict[tuple(seq_tokens)][::-1][1:]
        else:
            tree = parse_letters(seq_tokens, max_based=self.max_based_parsing, merge_left=self.merge_left_parsing)
            self.parse_dict[tuple(seq_tokens)] = tree
            tree = tree[::-1][1:]

        words_out = []
        current_layer = [hidden]

        for layer in tree:
            next_layer = []
            for index, node in enumerate(layer):
                if len(node) == 1:
                    next_layer.append(current_layer[index])
                else:
                    output, left = self.left_child(self.init_hidden(), current_layer[index])
                    output, right = self.right_child(self.init_hidden(), current_layer[index])
                    next_layer.append(left)
                    next_layer.append(right)

            current_layer = next_layer

        if words_out == []:
            for elt in current_layer:
                words_out.append(nn.LogSoftmax()(self.out(elt).view(-1).unsqueeze(0)))
        else:
            index = 0
            for elt in current_layer:
                words_out[index] = torch.cat((words_out[index], nn.LogSoftmax()(self.word_out(elt).view(-1).unsqueeze(0))), 0)
                index += 1

        # shape (max_target_seq_length, batch_size, vocab_size)
        return torch.cat(words_out, 0).unsqueeze(1)

    
    # No batch size is included, because the only allowed batch size is 1
    def init_hidden(self):
        return torch.zeros(1,1,self.hidden_size).to(device=device)








####################################################################
# TPR architectures
####################################################################




class OuterProduct(nn.Module):
    def __init__(self):
        super(OuterProduct, self).__init__()

    def forward(self, input1, input2):

        einsum = torch.einsum('blf,blr->blfr', (input1, input2))
        outputs = einsum.view(einsum.shape[0], einsum.shape[1], -1)
        summed_outputs = torch.sum(outputs, dim=1).unsqueeze(0)

        return outputs.transpose(0,1), summed_outputs


# Defines the tensor product, used in tensor product representations
class SumFlattenedOuterProduct(nn.Module):
    def __init__(self):
        super(SumFlattenedOuterProduct, self).__init__()
           
    def forward(self, input1, input2):
        
        sum_outer_product = torch.bmm(input1.transpose(1,2), input2)
        flattened_sum_outer_product = sum_outer_product.view(sum_outer_product.size()[0],-1).unsqueeze(0)

        return None, flattened_sum_outer_product


# Ensemble of many TensorProductEncoders to approximate many LLM layers at once
class TensorProductEncoderEnsemble(nn.Module):
    def __init__(self, ensemble_size=None, hidden_size=None, n_fillers=None, n_roles=None, filler_dim=None, role_dim=None, seq2roles=None, has_linear_layer=True, return_bindings=False):
        super(TensorProductEncoderEnsemble, self).__init__()

        self.tpes = []
        for tpe_index in range(ensemble_size):
            setattr(self, "tpe_" + str(tpe_index), TensorProductEncoder(hidden_size=hidden_size, n_fillers=n_fillers, n_roles=n_roles, filler_dim=filler_dim, role_dim=role_dim, seq2roles=seq2roles, has_linear_layer=has_linear_layer, return_bindings=return_bindings))

    def forward(self, batch_list):

        output_list = []
        hidden_list = []

        for tpe_index, batch in enumerate(batch_list):

            outputs, hidden = getattr(self,"tpe_" + str(tpe_index))(batch)

            output_list.append(outputs)
            hidden_list.append(hidden)

        return output_list, hidden_list




# Tensor Product Encoder
class TensorProductEncoder(nn.Module):
    def __init__(self, hidden_size=None, n_fillers=None, n_roles=None, filler_dim=None, role_dim=None, seq2roles=None, has_linear_layer=True, return_bindings=False): 
        super(TensorProductEncoder, self).__init__()

        self.hidden_size = hidden_size

        # Vocab size for the fillers and roles
        self.n_fillers = n_fillers
        self.n_roles = n_roles

        # Embedding size for fillers and roles
        self.filler_dim = filler_dim
        self.role_dim = role_dim

        # Embeddings for fillers and roles
        # The padding_idx means that the padding token, 0, will be embedded
        # as a vector of all zeroes that get no gradient
        self.filler_embedding = nn.Embedding(self.n_fillers, self.filler_dim, padding_idx=config.PAD_TOKEN)
        self.role_embedding = nn.Embedding(self.n_roles, self.role_dim, padding_idx=config.PAD_TOKEN)

        # Function that takes in the batch and returns
        # the role ids for the sequences in the batch
        self.seq2roles = seq2roles

        self.return_bindings = return_bindings

        # Create a layer that will bind together the fillers
        # and roles and then aggregate the filler/role pairs.
        # The default is to use the tensor product as the binding
        # operation and elementwise sum as the aggregation operation.
        # These are implemented together with SumFlattenedOuterProduct()
        if return_bindings:
            self.bind_and_aggregate_layer = OuterProduct()
        else:
            self.bind_and_aggregate_layer = SumFlattenedOuterProduct()


        # Final linear layer that takes in the tensor product representation
        # and outputs an encoding of size self.hidden_size
        self.has_linear_layer = has_linear_layer
        if self.has_linear_layer:
            self.output_layer = nn.Linear(self.filler_dim * self.role_dim, self.hidden_size)


    # Function for a forward pass through this layer. Takes a list of fillers and 
    # a list of roles and returns a single vector encoding it.
    def forward(self, batch):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length).
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # input_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size


        # Establish what the fillers and roles are
        if "fillers" in batch:
            fillers = batch["fillers"]
            fillers = torch.LongTensor(fillers).to(device=device)
            roles = batch["roles"]
            roles = torch.LongTensor(roles).to(device=device)
            roles = self.role_embedding(roles)
        else:
            fillers, role_lists = self.seq2roles.assign_roles_batch(batch)
            fillers = torch.LongTensor(fillers).to(device=device)

            roles = None
            for role_list in role_lists:

                sub_roles = torch.LongTensor(role_list).to(device=device)
                sub_roles = self.role_embedding(sub_roles)

                if roles is None:
                    roles = sub_roles
                else:
                    roles = roles + sub_roles

        # Embed the fillers
        fillers = self.filler_embedding(fillers)

        # Bind and aggregate the fillers and roles
        outputs, hidden = self.bind_and_aggregate_layer(fillers, roles)
        
        # Pass the encoding through the final linear layer
        if self.has_linear_layer:
            hidden = self.output_layer(hidden)

            if self.return_bindings:
                outputs = self.output_layer(outputs)


        # hidden is shape (1, batch_size, hidden_size)
        # outputs is shape (seq_len, batch_size, hidden_size)
        return outputs, hidden




# Tensor Product Decoder
# This is not used in the paper and may not be up to date
class TensorProductDecoder(nn.Module):
    def __init__(self, hidden_size=None, n_fillers=None, n_roles=None, filler_dim=None, role_dim=None, seq2roles=None, has_linear_layer=False, encoding_is_seq=False, ignore_defaults=False):
        super(TensorProductDecoder, self).__init__()

        self.hidden_size = hidden_size

        self.n_fillers = n_fillers
        self.n_roles = n_roles

        self.filler_dim = filler_dim
        self.role_dim = role_dim

        # Embeddings for fillers and roles
        # The padding_idx means that the padding token, 0, will be embedded
        # as a vector of all zeroes that get no gradient
        self.filler_embedding = nn.Embedding(self.n_fillers, self.filler_dim, padding_idx=config.PAD_TOKEN)
        self.role_embedding = nn.Embedding(self.n_roles, self.role_dim, padding_idx=config.PAD_TOKEN)

        self.seq2roles = seq2roles

        self.has_linear_layer = has_linear_layer
        if self.has_linear_layer:
            self.pre_linear = None
            self.input_layer = nn.Linear(self.hidden_size, self.filler_dim*self.role_dim)

        self.encoding_is_seq = encoding_is_seq
        self.ignore_defaults = ignore_defaults

    def forward(self, batch, output, hidden, tf_ratio=None):
      
        if self.encoding_is_seq:
            hidden = torch.sum(output, dim=0).unsqueeze(0)

        if self.has_linear_layer:
            if self.pre_linear is not None:
                hidden = hidden + self.pre_linear
            hidden = self.input_layer(hidden)


        # Reshape the hidden state into a matrix
        # to be viewed as a TPR
        hidden = hidden.transpose(0,1).transpose(1,2)
        hidden = hidden.view(-1,self.filler_dim,self.role_dim)

        # Determine the roles to be unbound from
        if "roles" in batch:
            # This form of passing in the roles
            # just includes one role scheme
            roles = batch["roles"]
        else:
            _, roles = self.seq2roles.assign_roles_batch(batch)

            # Having the role scheme be a summation of multiple schemes is only supported
            # for the TensorProductEncoder. For the decoder, we always assume that the list
            # of role schemes only has one element - hence the use of [0]
            roles = roles[0]

        roles = torch.LongTensor(roles).to(device=device)

        # Get the role unbinding vectors, and multiply them
        # by the TPR to get the guess for the filler embedding
        roles_emb = self.role_embedding(roles)
        filler_guess = torch.bmm(roles_emb, hidden.transpose(1,2))

        # Find the distance between the filler embedding guess
        # and all actual filler vectors, then use those distance
        # as logits that are the input to the NLLLoss
        filler_guess_orig_shape = filler_guess.shape
        filler_guess = filler_guess.reshape(-1, filler_guess_orig_shape[-1]).unsqueeze(1)
        comparison = self.filler_embedding.weight.unsqueeze(0)


        dists = (filler_guess - comparison).pow(2).sum(dim=2).pow(0.5).reshape(filler_guess_orig_shape[0], filler_guess_orig_shape[1], -1)
        dists = -1*dists.transpose(0,1)

        if self.ignore_defaults:
            # Don't consider the default fillers (PAD, SOS, EOS)
            dists[:,:,0] = -1*math.inf
            dists[:,:,1] = -1*math.inf
            dists[:,:,2] = -1*math.inf

        dists = F.log_softmax(dists, dim=2)
        return dists






# Atomic Pair Encoder
class AtomicPairEncoder(nn.Module):
    def __init__(self, hidden_size=None, n_pairs=None, pair_dim=None, has_linear_layer=True, seq2pairs=None): 
        super(AtomicPairEncoder, self).__init__()

        self.hidden_size = hidden_size

        # Vocab size for the pairs
        self.n_pairs = n_pairs

        # Embedding size for pairs
        self.pair_dim = pair_dim

        # Embeddings for pairs
        # The padding_idx means that the padding token, 0, will be embedded
        # as a vector of all zeroes that get no gradient
        self.pair_embedding = nn.Embedding(self.n_pairs, self.pair_dim, padding_idx=config.PAD_TOKEN)

        # Function that takes in the batch and returns
        # the pair ids for the sequences in the batch
        self.seq2pairs = seq2pairs

        # Final linear layer that takes in the sum of the pair embeddings
        # and outputs an encoding of size self.hidden_size
        self.has_linear_layer = has_linear_layer
        if self.has_linear_layer:
            self.output_layer = nn.Linear(self.pair_dim, self.hidden_size)


    # Function for a forward pass through this layer. Takes a list of pairs 
    # and returns a single vector encoding it.
    def forward(self, batch):

        # batch: dict with keys input_seq, target_seq, input_lengths, target_lengths
        # input_seq is a list of shape = (batch_size, max_seq_length).
        # input_seq is already padded with zeroes to deal with
        #     variable sequence lengths within the batch
        # input_seq is already formatted as numerical indices for the tokens
        # input_lengths is the lengths of all the sequences pre-padding.
        #     It is a list of length batch_size

        pairs = self.seq2pairs.assign_pairs_batch(batch)
        pairs = torch.LongTensor(pairs).to(device=device)

        # Embed the pairs
        pairs = self.pair_embedding(pairs)

        hidden = torch.sum(pairs, dim=1).unsqueeze(0)

        
        # Pass the encoding through the final linear layer
        if self.has_linear_layer:
            hidden = self.output_layer(hidden)


        # hidden is shape (1, batch_size, hidden_size)
        # outputs is shape (seq_len, batch_size, hidden_size)
        return None, hidden





####################################################################
# LLM architectures and LLM-related functions
####################################################################


class HiddenDecoder(nn.Module):
    def __init__(self, vocab_size=None, size_to_compress=None, hidden_size=None, emb_size=None, n_layers=1, dropout=0.1, max_length=30,  n_head=None, dim_feedforward=None,  indices2tokens=None):
        super(HiddenDecoder, self).__init__()

        self.decoder = DecoderTransformer(vocab_size=vocab_size, hidden_size=hidden_size, n_layers=n_layers, dropout=dropout, n_head=n_head, dim_feedforward=dim_feedforward, max_length=max_length, bottleneck=True, no_eos=False)
        self.compress_layer = nn.Linear(size_to_compress, hidden_size)

    def forward(self, batch, tf_ratio=0.0):

        # Encode
        hidden = batch["encoding"]
        hidden = self.compress_layer(hidden)

        # Decode
        log_probs = self.decoder(batch, None, hidden, tf_ratio=tf_ratio)
        topv, topi = log_probs.transpose(0,1).topk(1)
        preds = topi.squeeze(2).tolist()

        # preds is a list of shape (batch_size, max_target_seq_length)
        # probs are shape (max_target_seq_length, batch_size, vocab_size)
        return preds, log_probs



class HiddenOnlyDecoder(nn.Module):
    def __init__(self, vocab_size=None, size_to_compress=None, hidden_size=None, emb_size=None, n_layers=1, dropout=0.1, max_length=30,  n_head=None, dim_feedforward=None,  indices2tokens=None):
        super(HiddenOnlyDecoder, self).__init__()

        self.decoder = DecoderTransformer(vocab_size=vocab_size, hidden_size=hidden_size, n_layers=n_layers, dropout=dropout, n_head=n_head, dim_feedforward=dim_feedforward, max_length=max_length, bottleneck=True, no_eos=False)
        self.compress_layer = nn.Linear(size_to_compress, hidden_size)


    def forward(self, batch, output, hidden, tf_ratio=0.0):

        # Encode
        hidden = self.compress_layer(hidden)

        # Decode
        log_probs = self.decoder(batch, None, hidden, tf_ratio=tf_ratio)

        # preds is a list of shape (batch_size, max_target_seq_length)
        # probs are shape (max_target_seq_length, batch_size, vocab_size)
        return log_probs










# Functions from here: https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py
def _apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    first_half, second_half = torch.chunk(x, 2, dim=-1)
    first_ = first_half * cos - second_half * sin
    second_ = second_half * cos + first_half * sin
    return torch.cat((first_, second_), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = _apply_rotary_emb(q, cos, sin)
    k_embed = _apply_rotary_emb(k, cos, sin)
    return q_embed, k_embed


def kv_from_hidden(model, encoding, hidden):

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]
    batch_size, seq_len = input_ids.shape

    # All tokens in the sequence get a position id, which is
    # its 0-indexed position
    position_ids = torch.arange(len(input_ids[0])).unsqueeze(0).repeat(len(input_ids), 1).to(device)
    cos, sin = model.model.rotary_emb(hidden[0], position_ids)

    n_q_heads = model.config.num_attention_heads
    n_kv_heads = model.config.num_key_value_heads

    reconstructed_kv = []

    for layer_index, layer in enumerate(model.model.layers):
        prev_hidden = hidden[layer_index]
        normed_prev_hidden = layer.input_layernorm(prev_hidden)

        q_out_size = layer.self_attn.q_proj.out_features
        k_out_size = layer.self_attn.k_proj.out_features
        v_out_size = layer.self_attn.v_proj.out_features

        d_q  = q_out_size // n_q_heads
        d_kv = k_out_size // n_kv_heads

        queries = layer.self_attn.q_proj(normed_prev_hidden)
        keys = layer.self_attn.k_proj(normed_prev_hidden)
        values = layer.self_attn.v_proj(normed_prev_hidden)

        queries = queries.view(batch_size, seq_len, n_q_heads,  d_q).permute(0, 2, 1, 3).contiguous()
        keys = keys.view(batch_size, seq_len, n_kv_heads, d_kv).permute(0, 2, 1, 3).contiguous()
        values = values.view(batch_size, seq_len, n_kv_heads, d_kv).permute(0, 2, 1, 3).contiguous()

        queries_rotary, keys_rotary = apply_rotary_pos_emb(queries, keys, cos, sin, position_ids)

        reconstructed_kv.append((keys_rotary, values))

    # reconstructed_kv: list of length n_layers
    #  - Each element is a tuple of shape 2 (the keys and the values)
    #  - Each element of that 2-tuple is of shape [batch_size, num_key_value_heads, max_seq_len, d_out_kv // num_key_value_heads]
    return reconstructed_kv



def generate_text_from_hidden(tokenizer, model_inputs, model, hidden, truncate_token=None, max_length=None):

    outputs = model(**model_inputs, output_hidden_states=True, use_cache=True)

    predicted_past_key_values = kv_from_hidden(model, model_inputs, hidden)
    predicted_past_key_values = DynamicCache(ddp_cache_data=predicted_past_key_values)

    last_hidden = hidden[-1][:, -1, :]
    next_token_logits = model.lm_head(last_hidden)

    all_logits = []
    all_logits.append(next_token_logits)

    next_token_id = torch.argmax(next_token_logits, dim=-1)
    generated_ids = model_inputs["input_ids"].tolist()
    generated_ids[0].append(next_token_id.item())

    for _ in range(max_length):
        outputs = model(input_ids=next_token_id.unsqueeze(0), past_key_values=predicted_past_key_values, use_cache=True)
        next_token_logits = outputs.logits[:, -1, :]
        all_logits.append(next_token_logits)
        next_token_id = torch.argmax(next_token_logits, dim=-1)
        generated_ids[0].append(next_token_id.item())
        predicted_past_key_values = outputs.past_key_values

        if truncate_token is not None:
            if next_token_id.item() == truncate_token:
                break

    answer = tokenizer.batch_decode(generated_ids, skip_special_tokens=False)[0]

    all_logits = torch.cat(all_logits, 0).unsqueeze(0)

    return answer, all_logits









if __name__ == "__main__":

    # Code for debugging purposes

    batch = {}
    batch["input_seq"] = [[7, 3, 4], [6, 0, 0]]
    batch["input_lengths"] = [3, 1]
    batch["target_seq"] = [[4, 3, 7], [6, 0, 0]]
    batch["target_lengths"] = [3, 1]

    enc = EncoderRNN(vocab_size=17, hidden_size=5, recurrent_unit="GRU", emb_size=7, n_layers=1, dropout=0.1)

    output, hidden = enc(batch)

    print(output.shape, hidden.shape)

    dec = DecoderRNN(vocab_size=17, hidden_size=5, recurrent_unit="GRU", emb_size=7, n_layers=1, dropout=0.1, max_length=30, no_eos=False)
    log_probs = dec(batch, output, hidden, tf_ratio=0.0)
    print(log_probs.shape)




    enc = EncoderTransformer(vocab_size=17, hidden_size=44, n_layers=5, dropout=0.2, n_head=4, dim_feedforward=176)
    output, hidden = enc(batch)
    print("tf encode", output.shape, hidden.shape)

    dec = DecoderTransformer(vocab_size=17, hidden_size=44, n_layers=5, dropout=0.1, n_head=4, dim_feedforward=176, max_length=19, bottleneck=False, no_eos=False)
    log_probs = dec(batch, output, hidden, tf_ratio=1.0)

    print("tf decode", log_probs.shape)


    op = SumFlattenedOuterProduct()
    #'blf,blr->blfr'
    t1 = torch.FloatTensor([[[7,1], [3,2], [4,3]], [[6,0], [0,0], [0,0]], [[1,2], [5,3], [1,4]]])
    t2 = torch.FloatTensor([[[4,3], [3,2], [7,1]], [[6,0], [0,0], [0,0]], [[3,7], [2,0], [6,8]]])
    prod1, prod2 = op(t1,t2)
    print(t1.shape)
    print(prod2.shape)
    print(prod2)

    15/0



    tpe = TensorProductEncoder(hidden_size=6, n_fillers=17, n_roles=23, filler_dim=3, role_dim=2, seq2roles=None, has_linear_layer=False, return_bindings=True)


    batch = {}
    batch["fillers"] = [[3, 5, 6], [2, 9, 0]]
    batch["roles"] = [[4,0,7], [4,5,7]]

    output, hidden = tpe(batch)
    print("tpe", output.shape, hidden.shape)
    print("tpe hidden", hidden)


    tpd = TensorProductDecoder(hidden_size=6, n_fillers=17, n_roles=23, filler_dim=3, role_dim=2, seq2roles=None, has_linear_layer=False, encoding_is_seq=False)

    print(tpd(batch, output, hidden)) 


