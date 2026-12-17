"""Wrapper for the Pix2Struct model."""

import torch
from PIL import Image
from secmlt.models.base_model import BaseModel
from secmlt.models.data_processing.data_processing import DataProcessing
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Pix2StructForConditionalGeneration
from typing import Union, List

class Pix2StructModelProcessor(DataProcessing):
    """Data processing utility for Pix2Struct model."""

    def __init__(self) -> None:
        self.processor = AutoProcessor.from_pretrained("google/pix2struct-docvqa-base")

    def _process(self, x: Image, q: str) -> torch.Tensor:
        return self.processor(images=x, text=q, return_tensors="pt")

    def invert(self, x: torch.Tensor) -> torch.Tensor:
        """Not implemented."""

    def decode(self, x):
        """Decode model outputs."""
        return self.processor.decode(x, skip_special_tokens=True)

    def get_input_ids(self, text: Union[List,str]):
        """Get tokenizer indexes from string."""
        if isinstance(text, str):
            return self.processor.tokenizer(text=text, return_tensors="pt").input_ids
        elif isinstance(text, list):
            if len(text) > 0:
                tokenized_list = []

                # TODO: improve, it's not needed the for loop
                for item in text:
                    tokenized = self.processor.tokenizer(text=item, return_tensors="pt").input_ids
                    tokenized_list.append(tokenized)
                    tokenized_list.append(torch.tensor([-1], dtype=torch.long).unsqueeze(0))
                
                tokenized_list.pop() # remove the last separator
                res = torch.cat(tokenized_list,dim=1)

                return res
            else:
                raise ValueError("You have to put at least one element") 
        elif text is None:
            return text
        else:
            raise ValueError("`text` has to be either list or str") 
    
    def reconstruct_targets(self, targets, separator=-1):
        res = []
        indices = (targets.flatten() == separator).to(dtype=torch.uint8).nonzero()
        
        if indices.numel() == 0: # edge case, just one target
            return targets

        start_index = 0
        for index in indices.squeeze(0):
            res.append(targets[:, start_index:index].squeeze(0))
            start_index = index + 1
        
        res.append(targets[:, index+1:].squeeze(0))
        for i in range(len(res)):
            assert res[i][-1] == self.processor.tokenizer.eos_token_id

        return res


class Pix2StructModel(BaseModel):
    """Wrapper for the DocVQA PyTorch model."""

    def __init__(self, device="cpu") -> None:
        model_name = "google/pix2struct-docvqa-base"
        self._model: torch.nn.Module = (
            Pix2StructForConditionalGeneration.from_pretrained(
                model_name,
            )
        ).to(device)
        self.model_processor = Pix2StructModelProcessor()

        # is this needed??
        self.auto_processor = AutoProcessor.from_pretrained(model_name, use_fast=True)

        super().__init__()

    def _get_device(self) -> torch.device:
        return next(self._model.parameters()).device

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return prediction from the Pix2Struct model."""
        return self.decision_function(x)[0]

    def _decision_function(self, x: torch.Tensor) -> torch.Tensor:
        """Not implemented"""

    def gradient(self, x: torch.Tensor, y: int) -> torch.Tensor:
        """
        Return the gradient of the loss w.r.t. the input.

        Parameters
        ----------
        x : torch.Tensor
            Input patches.
        y : int
            Target answer.

        Returns
        -------
        torch.Tensor
            Gradient of the loss w.r.t. x.
        """
        x = x.to(device=self._get_device())
        x.requires_grad = True
        loss = self.loss_fn(x=x, y=y)
        loss.backward()
        return x.grad

    def loss_fn(self, x: torch.Tensor,
                # y: str,
                y: torch.Tensor,
                attention_mask: torch.Tensor,
                margin=True,
                margin_weight: float = 0.1,
                margin_cap: float = 0.1,
                visualise=True):
        """
        Compute loss function.

        Parameters
        ----------
        x : torch.Tensor (float)
            Flattened patch embeddings of shape: [B, W_q]
        y : torch.Tensor (int)
            Target answer token IDs of shape: [B, W_a]
        attention_mask: torch.Tensor(int)
            Attention mask (against padding tokens) of shape: [B, W_q]
        margin: bool
            False for default pix2struct loss, True for Donut-style margin loss per token

        Returns
        -------
        predictions: torch.Tensor
            The predictions from the model.
        loss: torch.Tensor
            The loss.
        """
        device = self._get_device()
        x = x.to(device=device)
        y = y.to(device=device)
        attention_mask = attention_mask.to(device=device)
        
        if margin:
            
            predictions = self._model(
                labels=y,
                flattened_patches=x,
                attention_mask=attention_mask, 
            ) 
            
            #### DONUT MARGIN LOSS
            # intercept the predicted logits and apply the Donut loss function:
            logits = predictions.logits # [B:1, W:7, V:5244]
            output_ids = logits.argmax(dim=2)
            output_scores = logits.max(dim=2).values
    
            target_answer_ids = y.squeeze(0)
    
            total_loss = logits.sum() * 0.0


            # token_losses = []

            # ### LOOP VERSION
            # for i in range(len(target_answer_ids)):
            #     logit_position = i
                
                
            #     current_logits = logits[:, logit_position, :] # shape batch, tokens, voc_size
                
            #     top1_logit, top1_idx = torch.max(current_logits, dim=-1)
                
            #     target_id = target_answer_ids[i]
            #     target_logit = current_logits[0, target_id]

            #     if top1_idx.item() != target_id:
            #         token_loss = top1_logit.squeeze() - target_logit
            #         total_loss += token_loss
            #     else:
            #         # set loss to 0 for this token:
            #         token_loss = torch.Tensor([0]).to(device)
                
            #     token_losses.append(token_loss)

            ### BATCHED VERSION
            # target_answer_ids as a tensor on the same device
            # target_ids = torch.tensor(target_answer_ids, device=logits.device)
            
            # grab all token logits at once
            token_logits = logits[0, :len(target_answer_ids), :]  # (num_tokens, vocab_size)
            
            top1_logits, top1_indices = torch.max(token_logits, dim=-1)  # (num_tokens,)
            target_logits = token_logits[torch.arange(len(target_answer_ids), device=logits.device), target_answer_ids]  # (num_tokens,)
            
            # mask: only count tokens where top1 isn't the target
            top_mask = top1_indices != target_answer_ids

            wrong_token_losses = (top1_logits - target_logits) * top_mask.float()
            wrong_avg_loss = wrong_token_losses.mean()  # always >= 0; == 0 iff all tokens correct

            token_losses = wrong_token_losses
            if margin_weight > 0:
                correct_mask = ~top_mask
                runner_up_logits = token_logits.topk(2, dim=-1).values[:, 1]
                retention = (-margin_weight * (target_logits - runner_up_logits)).clamp(min=-margin_cap)
                token_losses = token_losses + retention * correct_mask.float()

            avg_loss = token_losses.mean()
            
            if visualise:
                #### format whole to easily compare per-token loss:
                from jnd.viz import show_token_loss
                decode = self.auto_processor.tokenizer.decode
                output_strs = [decode(x, skip_special_tokens=False) for x in output_ids[0]]
                target_strs = [decode(x, skip_special_tokens=False) for x in target_answer_ids]
                show_token_loss(output_ids[0], target_answer_ids, token_losses, output_strs, target_strs)

            ### original loss in model forward pass (after the decoder):
            # loss = nn.CrossEntropyLoss(ignore_index=100, reduction='mean')(logits.contiguous().view(-1, logits.size(-1)), y.contiguous().view(-1))
            return predictions, avg_loss, wrong_avg_loss
        else:
            predictions = self._model(
                labels=y,
                flattened_patches=x,
                # attention_mask handled internally by predictions?
            ) 
            
            return predictions, predictions.loss
        

    def train(self, dataloader: DataLoader) -> BaseModel:
        """Not implemented."""

    def torch_predict_teacher_forced(self, image: Image, questions: list, target_answers: list, skip=False, as_list=False):
        device = self._get_device()
        auto_processor = self.model_processor.processor
        # Process image+question as usual
        inputs = auto_processor(images=[image]*len(questions), text=questions, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        # Tokenize target answers and use them as decoder input for teacher forcing
        target_inputs = auto_processor.tokenizer(target_answers, return_tensors="pt", padding=True)
        label_ids = target_inputs["input_ids"].to(device) # NOT the decoder input ids; these are the labels because they end with </s>
        self._model.eval()        
        with torch.no_grad():
            
            outputs = self._model(
                flattened_patches=inputs["flattened_patches"],
                attention_mask=inputs["attention_mask"],
                labels=label_ids,
            )
        predicted_ids = outputs.logits.argmax(dim=-1)
        
        if as_list:
            # as separated list of individual tokens
            output_strs = [auto_processor.decode(x) for x in predicted_ids[0]]
            return output_strs
        else:
            output_str = auto_processor.batch_decode(predicted_ids, skip_special_tokens=skip)
            return output_str
        
        # return auto_processor.batch_decode(predicted_ids, skip_special_tokens=skip)

    def torch_predict(self, image, questions, skip=False, as_list=False, skip_bos=True):
        device = self._get_device()
        auto_processor = self.model_processor.processor
        inputs = auto_processor(images=[image]*len(questions), text=questions, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # decoder_input_ids = torch.Tensor([[0]]).long().to(device) # BOS pad token should be supplied as in training
        
        # autoregressive generation
        self._model.eval()

        generated_ids = self._model.generate(
            flattened_patches = inputs["flattened_patches"],
            attention_mask = inputs["attention_mask"],
            # decoder_input_ids = decoder_input_ids,
            max_new_tokens=50, 
            # forced_bos_token_id=None, # non-forced token clamping to -inf
            )

        if skip_bos:
            generated_ids = generated_ids[:, 1:] # skip BOS token (which is only the seed, it's never generated)
        if as_list:
            # as separated list of individual tokens
            generated_strs = [auto_processor.decode(x) for x in generated_ids[0]]
            return generated_strs
            
        else:
            # as single string
            generated_str = auto_processor.batch_decode(generated_ids, 
                                                      skip_special_tokens=skip)
            return generated_str


def reconstruct(
    patches,
    patch_height=16,
    patch_width=16,
    num_channels=3,
    image_mean=0,
    image_std=1,
):
    """Reconstruct the image from the patches."""
    num_patches = patches.shape[0]
    row_ids = patches[:, 0].long() - 1
    col_ids = patches[:, 1].long() - 1
    num_rows = row_ids.max() + 1
    num_cols = col_ids.max() + 1

    # Reshape patches in one step
    patches = patches[:, 2:].view(num_patches, patch_height, patch_width, num_channels)

    # Rearrange patches into proper grid layout
    output = torch.zeros(
        (num_rows, num_cols, patch_height, patch_width, num_channels),
        device=patches.device,
        dtype=patches.dtype,
    )

    # Place patches in correct positions
    output[row_ids, col_ids] = patches

    # Reshape to final image dimensions
    output = output.permute(0, 2, 1, 3, 4).reshape(
        num_rows * patch_height,
        num_cols * patch_width,
        num_channels,
    )

    # Apply normalization
    return output * image_std + image_mean
