# Aster AI training lab

Is lab mein Roman Urdu guide ke examples ko local CPU par chala sakte hain.
Hugging Face ki Transformers library architectures deti hai. Default run mein
weights random shuru hote hain aur tokenizer bhi apne training data se banta hai.
`--base` se aap khud pehle ka checkpoint select kar sakte hain.
[CPU results](RESULTS.md) mein actual quality aur limitations dekhein.

## PowerShell se training

Repo root mein Python 3.13 aur uv ke saath alag environment banayein.
[SQuAD setup](../README.md#train-aster-from-scratch) se sirf dataset download
karein agar 64 documents wala run repeat karna hai. File na ho to locally
reviewed notes use honge aur document count kam ho sakta hai.

```powershell
uv venv ml/translation/artifacts/lab-env --python 3.13
$py = '.\ml\translation\artifacts\lab-env\Scripts\python.exe'
uv pip install --python $py torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $py -r ml/translation/lab/requirements.txt
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
& $py -m unittest -v ml.translation.lab.checks
$run = 'ml/translation/artifacts/my-run'
& $py -m ml.translation.lab.training --output $run --context 768 --epochs 2 --documents 64 --test
& $py -m ml.translation.lab.experiments --model "$run/sft/best" --output "$run/exercises" --trl
& .\ml\translation\artifacts\lab-env\Scripts\tensorboard.exe --logdir $run
```

Har run ka naya folder rakhein. `pretrain/best` mein next-token model aur
`sft/best` mein supervised fine-tuning ka selected checkpoint milta hai.
`report.json` mein splits, optimizer steps, validation loss aur optional test
perplexity milti hai. `exercises/metrics.json` har exercise ke baad update hoti hai.
Experiments ke liye isi lab ka full local checkpoint aur tokenizer use karein.
Weights, Arrow data aur logs `artifacts` mein local rehte hain.

### Qwen3 aur adapters

```powershell
$q = 'ml/translation/artifacts/my-qwen'
& $py -m ml.translation.lab.training --family qwen3 --include-chat --context 768 --epochs 3 --lr .002 --output $q
& $py -m ml.translation.lab.training --base "$q/pretrain/best" --skip-pretrain --include-chat --context 768 --epochs 35 --lr .003 --output "$q-chat"
& $py -m ml.translation.lab.training --base "$run/pretrain/best" --skip-pretrain --mode lora --context 768 --output "$run-lora"
```

`--include-chat` reviewed `examples/scratch_chat.jsonl` ko train split mein
shamil karta hai. Private conversations use nahi hoti. `--mode` ki choices
`full`, `lora`, `prefix` aur `prompt` hain. SFT resume karne ke liye wohi
base, tokenizer, data, flags aur `--skip-pretrain` ke saath
`--resume path/to/sft/checkpoint-N` dein. Pretraining ke liye
`--resume-pretrain path/to/pretrain/checkpoint-N` use karein.
Sirf trusted checkpoints load karein.

## Guide ke concepts kahan hain

| Module | Exercise |
| --- | --- |
| [basics.py](basics.py) | Softmax aur gradient ka numerical check, embeddings, positional encoding, masked self-attention, residual, FFN aur next-token loss. Pehle ek capital, phir chaar aur unseen wording. |
| [corpus.py](corpus.py) | Text cleaning, basic redaction, template hashes, split checks, pandas, Arrow, Hugging Face Datasets, byte BPE, WordPiece, Unigram aur SentencePiece. Prompt aur padding ka loss ignore hota hai. |
| [models.py](models.py) | BERT masked tokens, T5 span corruption aur denoising, GPT-2, Llama, Qwen3, Falcon, Mistral aur Mixtral. MHA, GQA, MQA, learned positions, RoPE, ALiBi, sliding window, MoE, LayerNorm aur RMSNorm. Teacher/student distillation aur KV cache ke saath greedy, sampling aur beam decoding. |
| [training.py](training.py) | Trainer, Accelerate, full SFT, PEFT adapters, clipping, gradient accumulation, warmup, scheduling, validation aur checkpoint selection. |
| [systems.py](systems.py) | Sparse attention, partitioned computations, weighted gradients aur SGD, momentum, RMSprop, Adam, AdamW, Adafactor comparison. CPU par partitions ek hi process mein hain. |
| [feedback.py](feedback.py) | Synthetic intent labels par prompt baseline aur LoRA. Preference pairs, DPO aur optional [TRL DPOTrainer](https://huggingface.co/docs/trl/v0.26.2/en/dpo_trainer), learned reward aur critic ke saath PPO, AI judge ke saath RLAIF aur verifiable label reward ke saath GRPO. Yeh single-token exercises hain. Real human feedback collect nahi kiya gaya. |
| [experiments.py](experiments.py) | Group-wise exact match, BLEU aur ROUGE-L, pass@k calculation. Intent ke liye precision, recall, F1 aur accuracy. |
| [Django workspace](../../../apps/translation/workspace.py) | Scratch aur Transformers mein verified answers aur [web retrieval](../live_sources.py). Live search se model weights update nahi hote. |

## Bara multilingual training run

Pehle [vector database setup](../RAG.md) ke mutabiq SQuAD training file aur
dev file download karein. Neeche wala command Hugging Face se
[OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) ke teen
language pairs ke pehle 100 training records per pair leta hai. Downloaded
files local cache mein rehti hain. Baad mein `--download` hata sakte hain.
Naye output folders use karein. Public examples mein noise ho sakti hai.
Production training se pehle examples, source terms aur translations review karein.

```powershell
$py = '.\ml\translation\artifacts\lab-env\Scripts\python.exe'
$root = 'ml/translation/artifacts'
$env:PYTHONUTF8 = '1'
& $py -m ml.translation.lab.prepare --output "$root/mix-v1" --qa 256 --opus en-ur en-fr ar-en --download
& $py -m ml.translation.lab.training --examples "$root/mix-v1" --output "$root/gpt-mix-v1" --width 160 --layers 3 --vocab 2048 --context 1024 --include-chat --documents 160 --epochs 1 --test
& $py -m ml.translation.lab.preferences --model "$root/gpt-mix-v1/sft/best" --output "$root/mix-dpo"
```

`prepare` passage ke saath sawal aur answer banata hai. Data ke hashes
aur accepted counts ka record `manifest.json` mein milta hai. Validation
aur test prompts separate rehte hain. Bare runs ke liye `--qa` aur
`--documents` barha sakte hain. SQuAD passages ki length aur duplicate
checks ki wajah se kam examples accept ho sakte hain. `--width`,
`--layers` aur `--vocab` naya model banate waqt apply hote hain.
Pehle RAM aur VRAM ka andaza lagayein. GPT-2 ke 24 layers aur width
2048 mein sirf decoder blocks mein taqreeban 1.2 billion parameters
honge. Yeh configuration is CPU run mein train nahi hui.

### Feedback ke saath tuning

`preferences` full assistant response ki log probability par DPO loss
lagata hai. Default mein reviewed examples ke references aur jaan boojh
kar mismatched responses se synthetic exercise hoti hai. Apne reviewed
pairs use karne ke liye `--reviewed path/to/preferences.jsonl` aur naya
`--output` dein. Har prompt unique aur dono splits maujood hone chahiye.

```jsonl
{"split":"train","reviewed":true,"message":"Say hello","chosen":"Hello!","rejected":"Goodbye."}
{"split":"validation","reviewed":true,"message":"Thank the team","chosen":"Thank you, team.","rejected":"I will start tomorrow."}
```

Local files mein identifiers aur private messages na daalein. Training
ke liye live chats automatically collect nahi hoti. Adapter ki validation
`preferences.json` mein check karein. Naya adapter automatically deploy
nahi hota. CUDA-enabled PyTorch ke saath preferences aur encoder ke liye
`--device cuda` available hai. SFT mein Trainer device select karta hai.

## Django aur FastAPI par local checks

Django ke liye pehle [project setup](../../../README.md) aur migrations
complete karein. Alag PowerShell mein lab ka Python aur saved run path set karein.

```powershell
$py = '.\ml\translation\artifacts\lab-env\Scripts\python.exe'
$run = 'ml/translation/artifacts/my-run'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSLATION_BACKEND = 'transformers'
$env:TRANSLATION_HF_MODEL = "$run/sft/best"
$env:TRANSLATION_LOAD_IN_4BIT = '0'
& $py manage.py runworkspace 127.0.0.1:8010
```

[Workspace kholein](http://127.0.0.1:8010/translate/). Adapter ke liye
`TRANSLATION_HF_MODEL` mein matching base aur `TRANSLATION_ADAPTER` mein
adapter ka folder dein. HF offline mode sirf Hub par apply hota hai.
General web search aur release notes band karne ke liye `ASTER_LIVE_SOURCES=0`
rakhein. Package registry checks phir bhi internet use kar sakte hain.
Authenticated GET `/translate/workspace/orders/<uuid>/` apne order ki promised
delivery aur item count Django database se parhta hai. Refund field maujood
nahi hai is liye status `unknown` hai. Yeh alag read-only endpoint hai.
Customer record model ya web search mein nahi bheja jata.

FastAPI ke liye `$py` aur `$run` dobara set karein. Local token process ke
liye generate karein aur usay Git mein save na karein.

```powershell
$env:ASTER_LAB_MODEL = "$run/sft/best"
$env:ASTER_LAB_INTENT = "$run/exercises/intent_adapter"
$env:ASTER_LAB_TOKEN = & $py -c "import secrets; print(secrets.token_urlsafe(32))"
& $py -m uvicorn ml.translation.lab.serve:app --host 127.0.0.1 --port 8011
```

`POST /intent` par `Authorization: Bearer <token>` aur JSON
`{"text":"Please stop sending newsletters"}` bhejein. Model pricing, support
ya unsubscribe predict karta hai. Kisi account mein tabdeeli nahi karta.

## GPU par optional experiments

Compatible CUDA PyTorch aur zaroori GPU packages alag environment mein
install karein. [QLoRA trainer](../train.py) NF4 aur bitsandbytes ka path
deta hai. Lab mein suitable `--base` ke saath `--precision bf16`,
`--checkpointing` aur FlashAttention 2 install kar ke `--flash` try karein.
Multi-GPU Linux ke liye examples neeche hain. Base mein chat template aur
matching tokenizer hona chahiye.

```bash
torchrun --nproc-per-node=2 -m ml.translation.lab.training --base ./base --skip-pretrain --context 768 --sharding fsdp --output ml/translation/artifacts/fsdp
python -m ml.translation.lab.vllm_probe --model ./base --tensor 2 --pipeline 1
```

DeepSpeed ke liye `--sharding zero3` aur [ZeRO config](zero3.json) hai.
Compatible MoE model ke liye probe mein `--experts` hai.
[vLLM parallel serving guide](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
se hardware aur model compatibility check karein. CPU lab mein GPU paths test nahi hue.
