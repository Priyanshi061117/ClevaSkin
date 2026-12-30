import json, argparse, random
from pathlib import Path
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from datasets import Dataset

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--pairs',default='rag/minilm_training_pairs_revised.jsonl'); ap.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2'); ap.add_argument('--out',default='rag/finetuned_minilm'); ap.add_argument('--epochs',type=int,default=2); ap.add_argument('--batch',type=int,default=32); args=ap.parse_args()
 rows=[]
 for l in open(args.pairs,encoding='utf8'):
  try:r=json.loads(l)
  except:continue
  if r.get('anchor') and r.get('positive'): rows.append({'anchor':r['anchor'],'positive':r['positive']})
 random.seed(42); random.shuffle(rows)
 if len(rows)<100: raise SystemExit('Too few pairs; check the input file.')
 # Training pairs are formatted for MultipleNegativesRankingLoss; benchmark queries must remain separate.
 ds=Dataset.from_list(rows)
 model=SentenceTransformer(args.model)
 loss=losses.MultipleNegativesRankingLoss(model)
 training_args=SentenceTransformerTrainingArguments(output_dir=args.out+'_checkpoints',num_train_epochs=args.epochs,per_device_train_batch_size=args.batch,learning_rate=2e-5,warmup_ratio=0.1,fp16=False,logging_steps=100,save_strategy='epoch',report_to='none')
 trainer=SentenceTransformerTrainer(model=model,args=training_args,train_dataset=ds,loss=loss)
 trainer.train(); Path(args.out).mkdir(parents=True,exist_ok=True); model.save(args.out)
 print('Saved fine-tuned model to',args.out)
if __name__=='__main__': main()
