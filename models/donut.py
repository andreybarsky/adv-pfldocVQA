"""Wrapper for the Donut model."""

import torch
from PIL import Image
from secmlt.models.base_model import BaseModel
from secmlt.models.data_processing.data_processing import DataProcessing
from torch.utils.data import DataLoader
from transformers import AutoProcessor, AutoModelForVision2Seq
from typing import Union, List

import numpy as np

import logging
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
logger = logging.getLogger(__name__)

class DonutModelProcessor(DataProcessing):
    """Data processing utility for Donut model."""

    def __init__(self) -> None:
        self.processor = AutoProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa", use_fast=True)

    def _process(self, x: Image, q: str) -> torch.Tensor:
        return self.processor(images=x, text=q, return_tensors="pt")

    def invert(self, x: torch.Tensor) -> torch.Tensor:
        """Not implemented."""

    def decode(self, x):
        """Decode model outputs."""
        return self.processor.decode(x, skip_special_tokens=True)

    def get_input_ids_old(self, text: str):
        """Get tokenizer indexes from string."""
        return self.processor.tokenizer(text=text, return_tensors="pt").input_ids

    def get_input_ids(self, text: Union[List,str]):
        # get eos token tensor
        eos_id = self.processor.tokenizer.eos_token_id
        eos = torch.tensor([eos_id])
        
        if isinstance(text, str):
            return self.processor.tokenizer(text=text, return_tensors="pt").input_ids
        elif isinstance(text, list):
            if len(text) > 0:
                tokenized_list = []
                #target_answer_str = "No answer</s_answer>" # TODO: TOGLIERE
                # TODO: improve, it's not needed the for loop
                for item in text:
                    item += "</s_answer>"
                    tokenized = self.processor.tokenizer(text=item, 
                                                         add_special_tokens=False,
                                                         return_tensors="pt").input_ids
                    
                    #tokenized = torch.cat((tokenized,eos.unsqueeze(0)), dim=1)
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

    # def old_get_input_ids(self, text: Union[List,str], targets:Union[List,str]):
    #     """Get tokenizer indexes from questions."""
    #     if isinstance(text, str) and isinstance(targets, str):
    #         task_prompt = f"<s_docvqa><s_question>{text}</s_question><s_answer>{targets}</s_answer>"
    #         return self.auto_processor.tokenizer(text=task_prompt, return_tensors="pt").input_ids
    #     elif isinstance(text, list) and isinstance(targets,list):
    #         assert len(text) == len(targets)

    #         if len(text) > 0:
    #             tokenized_list = []

    #             for question, target in zip(text, targets):
    #                 task_prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>{target}</s_answer>"
    #                 #task_prompt = f"{target}</s_answer>" # TODO: new target, remove
    #                 tokenized = self.processor.tokenizer(text=task_prompt, return_tensors="pt").input_ids
    #                 tokenized_list.append(tokenized)
    #                 tokenized_list.append(torch.tensor([-1], dtype=torch.long).unsqueeze(0)) # TODO: remove embedded separator
                
    #             tokenized_list.pop() # remove the last separator
    #             res = torch.cat(tokenized_list,dim=1)

    #             return res
    #         else:
    #             raise ValueError("You have to put at least one element") 
    #     elif text is None:
    #         return text
    #     else:
    #         raise ValueError("`text` has to be either list or str") 
    
    def reconstruct_targets(self, targets, separator=-1): # TODO: put in a shared class
        res = []
        indices = (targets.flatten() == separator).to(dtype=torch.uint8).nonzero()
        
        if indices.numel() == 0: # edge case, just one target
            return targets

        start_index = 0
        for index in indices.squeeze(0):
            res.append(targets[:, start_index:index].squeeze(0))
            start_index = index + 1
        
        res.append(targets[:, index+1:].squeeze(0))
        # eos_token_id = self.processor.tokenizer.eos_token_id
        # for i in range(len(res)):
        #     assert res[i][-1] == eos_token_id

        return res


class DonutModel(BaseModel):
    """Wrapper for the DocVQA PyTorch model."""
    MAX_OUTPUT_TOKENS = 50

    def __init__(self, device="cpu") -> None:
        model_name = "naver-clova-ix/donut-base-finetuned-docvqa"
        self._model: torch.nn.Module = (
            AutoModelForVision2Seq.from_pretrained(
                model_name,
            )
        ).to(device)

        self.task_prompt = "<s_docvqa><s_question>{question}</s_question><s_answer>"

        # TODO: refactoring -> too many autoprocessor
        self.model_processor = DonutModelProcessor()
        self.auto_processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
        self._model.config.decoder_start_token_id = self.auto_processor.tokenizer.cls_token_id
        self._model.config.pad_token_id = self.auto_processor.tokenizer.pad_token_id
        super().__init__()

    def _get_device(self) -> torch.device:
        return next(self._model.parameters()).device

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return prediction from the Pix2Struct model."""
        return self.decision_function(x)[0]

    def _decision_function(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self._get_device())
        return self._model.generate(flattened_patches=x)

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
    
    def loss_fn(self, x: torch.Tensor,  # trains badly
                target_answer_ids: torch.Tensor, 
                question: str,
                margin_weight: float = 0.05, # weight of the margin separation loss term between top1 and top2 tokens (when the top1 is already correct)
                margin_cap: float = 0.2, # negative loss hard limit for correct tokens
                visualise=True):
        
        device = self._get_device()
        processor = self.auto_processor

        # tokenize both prompt and target answer
        prompt = self.task_prompt.format(question=question)
        prompt_ids = processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids

        prompt_ids = prompt_ids.to(device)
        target_answer_ids = target_answer_ids.to(device)
        x = x.to(device)
        
        full_decoder_input_ids = torch.cat([
            prompt_ids, 
            target_answer_ids
        ], dim=1)
        
        outputs = self._model(
            pixel_values=x,
            decoder_input_ids=full_decoder_input_ids,
            # attention mask??
        )

        logits = outputs.logits
        total_loss = logits.sum() * 0.0
        target_answer_ids = target_answer_ids.squeeze(0)

        output_ids = logits.argmax(dim=2)
        output_scores = logits.max(dim=2).values

        num_correct_tokens = 0
        
        #### OLD LOOP LOSS
         ## Loss computation. Recall that the output has the same shape of the tokens provided as input into the decoder, together with the voc_size and the batch size

        # top1_indices = []
        # label_ids = []
        # token_losses = []

        # for i in range(len(target_answer_ids)):
        #     logit_position = prompt_ids.shape[1] + -1 + i
        #     current_logits = outputs.logits[:, logit_position, :] # shape batch, tokens, voc_size
            
        #     top1_logit, top1_idx = torch.max(current_logits, dim=-1)

        #     target_id = target_answer_ids[i]
        #     target_logit = current_logits[0, target_id]
            
        #     if top1_idx.item() != target_id:
        #         token_loss = top1_logit.squeeze() - target_logit
        #     else:
        #         token_loss = torch.Tensor([0.]).to(device).squeeze()

        #     if visualise: # for debugging
        #         top1_indices.append(top1_idx)
        #         label_ids.append(target_id)
        #         token_losses.append(token_loss)
                
        #     total_loss += token_loss

        # answer_position = prompt_ids.shape[1]-1

        # avg_loss = total_loss / len(target_answer_ids)            

        # #### BATCHED VERSION

        # token_logits = logits[0, :len(target_answer_ids), :]  # (num_tokens, vocab_size)

        # explicitly shift left the answer ids to include EOS token:
        label_ids = torch.cat([target_answer_ids, torch.tensor([processor.tokenizer.eos_token_id], device=device)])
        
        pred_answer_logits = logits[0, -len(label_ids):, :]
        # pred_answer_ids = pred_answer_logits.argmax(-1)
        
        top1_logits, top1_indices = torch.max(pred_answer_logits, dim=-1)  # (num_tokens,)
        target_logits = pred_answer_logits[torch.arange(len(label_ids), device=logits.device), label_ids]  # (num_tokens,)
        
        # mask: only count tokens where top1 isn't the target
        top_mask = top1_indices != label_ids

        num_correct_tokens = (top1_indices == label_ids).int().sum()

        wrong_token_losses = (top1_logits - target_logits) * top_mask
        wrong_avg_loss = wrong_token_losses.mean()  # always >= 0; == 0 iff all tokens correct

        token_losses = wrong_token_losses
        if margin_weight > 0:
            # For correct tokens reward separation: small negative loss proportional to
            # the gap between the target (top-1) and the runner-up, capped at -margin_cap.
            correct_mask = ~top_mask
            runner_up_logits = pred_answer_logits.topk(2, dim=-1).values[:, 1]
            retention = (-margin_weight * (target_logits - runner_up_logits)).clamp(min=-margin_cap)
            token_losses = token_losses + retention * correct_mask.float()

        avg_loss = token_losses.mean()
        
        if visualise:
            decode = self.auto_processor.tokenizer.decode
            batch_decode = self.auto_processor.tokenizer.batch_decode
            #### format whole to easily compare per-token loss:
            from jnd.viz import show_token_loss
            output_strs = [decode(x, skip_special_tokens=False) for x in top1_indices]
            target_strs = [decode(x, skip_special_tokens=False) for x in label_ids]
            show_token_loss(top1_indices, label_ids, token_losses, output_strs, target_strs)        




        ### batched:
        return pred_answer_logits, avg_loss, wrong_avg_loss

        ### loop:
        # return outputs.logits[:,answer_position:], avg_loss # total_loss

    def _debug_token_optimization(self, x, total_loss, target_answer_ids, prompt_ids, outputs):
        processor = self.auto_processor
        device = self._get_device()
        
        self._model.eval()
        with torch.no_grad():
            logger.info(f"###### Debug #####")
            logger.info(f"Loss: {total_loss.item():.4f}")
            
            # check each token in the target sequence, print the top k=5
            k = 5
            logger.info(f'\n top {k} TOKENS')
            for i in range(len(target_answer_ids)):
                logger.info(f"\n Token target n.{i} - {processor.decode(target_answer_ids[i])}")
                logit_position = prompt_ids.shape[1] - 1 + i
                step_logits = outputs.logits[:, logit_position, :]

                probs = torch.nn.functional.softmax(step_logits, dim=-1)
                top_k_probs, top_k_indices = torch.topk(probs, k=k)

                for j in range(k):
                    token_id = top_k_indices[0, j].item()
                    token_prob = top_k_probs[0, j].item()
                    decoded_token = processor.decode([token_id])
                    logger.info(f"\t\t{j+1}°: token='{decoded_token}', prob={token_prob:.4f}")

            generated_outputs = self._model.generate(
                pixel_values=x.to(device),
                decoder_input_ids=prompt_ids,
                max_length=self.MAX_OUTPUT_TOKENS,
                do_sample=False
            )
            generated_text = processor.batch_decode(generated_outputs, skip_special_tokens=False)[0]
            logger.info(f"GENERATED = {generated_text}")
            logger.info("#" * 40)

    def train(self, dataloader: DataLoader) -> BaseModel:
        """Not implemented."""

    def decision_function(self, x: torch.Tensor) -> torch.Tensor:
        """
        Prediction from the model.

        Parameters
        ----------
        x : torch.Tensor
            Input patches.

        Returns
        -------
        torch.Tensor
            Output from the model.
        """
        x = x.to(device=self._get_device())
        return self._decision_function(x)

    # autoregressive text generation conditioned on an image-question pair:
    def torch_predict(self, 
                      image, 
                      questions,
                     skip=False, 
                     as_list=False,
                     skip_bos=True):
        device = self._get_device()
        auto_processor = self.auto_processor
        
        prompts = [self.task_prompt.format(question=q) for q in questions]
        inputs = auto_processor(images=[image]*len(questions),
                                text=prompts, 
                                return_tensors="pt",
                                padding=True).to(device)

        self._model.eval()
        outputs = self._model.generate(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            max_length=self.MAX_OUTPUT_TOKENS,
            do_sample=False
        )

        # generate the answer and filter out special tokens
        if as_list:
            # as separated list of individual tokens
            generated_texts = [[auto_processor.decode(x) for x in o] for o in outputs]
            # return generated_strs
        else:
            # as single string
            generated_texts = auto_processor.batch_decode(outputs, skip_special_tokens=False)
            generated_texts = generated_texts
        
        answers = []

        for text in generated_texts:
            if skip:
                # remove padding and eos tokens
                if as_list:
                    clean_text = [t.replace(auto_processor.tokenizer.pad_token, "").replace(auto_processor.tokenizer.eos_token, "") for t in text]
                    clean_text = [t.replace('</s_answer>', '') for t in clean_text]
                else:
                    clean_text = text.replace(auto_processor.tokenizer.pad_token, "").replace(auto_processor.tokenizer.eos_token, "")
                    clean_text = clean_text.replace('</s_answer>', '')
            else:
                clean_text = text

            if skip_bos:
                # strip answer part from question part:
                if "<s_answer>" in clean_text:
                    if as_list:
                        answer_start_idx = np.argmax([t == '<s_answer>' for t in clean_text]);
                        # answer_end_idx = np.argmax([t == '</s_answer>' for t in clean_text]);
                        # answer = clean_text[answer_start_idx+1:answer_end_idx]
                        answer = clean_text[answer_start_idx+1:] # keep EOA and EOS
                        answers.append(answer)
                    else:
                        answer_part = clean_text.split("<s_answer>", 1)[1]
                        # answer = answer_part.split("</s_answer>", 1)[0]
                        answer = answer_part # keep EOA and EOS
                        answers.append(answer.strip())
                else:
                    print("*********************** DONUT ERROR")
                    print("Answer without <s_answer>")
                    print(f"Clean text = {clean_text}")
                    print("*********************** DONUT ERROR")
                    print("",flush=True)
            else:
                answers.append(clean_text)

        if as_list:
            return answers[0] # squeeze list of lists
        else:
            return answers

    # teacher-forced generation conditioned on an image-question pair and a target answer:
    def torch_predict_teacher_forced(self,    image: Image.Image, # or torch tensor of pixel values
                                          questions: list[str], 
                                     target_answers: list[str],
                                     skip=False,
                                     as_list=False,
                                    ):
        device = self._get_device()
        prompt = self.task_prompt.format(question=questions[0]) # builds prompt string: `<s_docvqa><s_question> ... </s_question><s_answer>`
        prompt_ids = self.auto_processor.tokenizer(prompt, add_special_tokens=False,
  return_tensors="pt").input_ids.to(device) # shape [1, P]

        target_str = target_answers[0] + "</s_answer>"
        target_ids = self.auto_processor.tokenizer(target_str, add_special_tokens=False,
  return_tensors="pt").input_ids.to(device) # builds target string: `answer</s_answer>` and tokenises to shape [1, T]

        full_decoder_input_ids = torch.cat([prompt_ids, target_ids], dim=1) # concatenated prompt-target tokens, what the decoder sees at every position simultaneously for teacher-forcing

        if not isinstance(image, torch.Tensor):
            assert isinstance(image, Image.Image)
            inputs = self.auto_processor(images=[image], return_tensors="pt").to(device) # casts pil image to pixel_values
        else:
            inputs = image
            assert inputs['pixel_values']

        self._model.eval()
        with torch.no_grad():
            
            # single forward pass: encoder takes image, decoder processes full_decoder_input_ids with causal masking
            outputs = self._model(pixel_values=inputs["pixel_values"], decoder_input_ids=full_decoder_input_ids)
            # outputs.logits has shape [1, P+T, vocab_size(57532)], each logit at position i predicting token at i+1

        
        answer_logits = outputs.logits[:, prompt_ids.shape[1]-1:] # slice from position P-1 onward, to get logits of generated answer tokens only, excluding unconstrained final token (not part of the loss), even though it's probably just </s> (EOS); has shape [1, T, vocab_size]
        output_ids = answer_logits.argmax(dim=-1)

        if as_list:
            # as separated list of individual tokens
            output_strs = [self.auto_processor.decode(x, skip_special_tokens=skip) for x in output_ids[0]]
            return output_strs
        else:
            output_str = self.auto_processor.batch_decode(output_ids, skip_special_tokens=skip)
            return output_str
        # output_strs = [self.auto_processor.decode(o, skip_special_tokens=skip) for o in output_ids]
            
            
        

  # Add this to DonutModel and call them side by side:

  # print("Autoregressive:", model.torch_predict(image, questions))
  # print("Teacher-forced:", model.torch_predict_teacher_forced(image, questions, ["your target"]))

