"""Answer-similarity metrics, same definitions as benchmark_student.py:
ROUGE-L F1 (no stemming), sentence BLEU (smoothing method 1),
BERTScore F1 (English, rescaled with baseline)."""


class Scorer:
    def __init__(self, device=None, with_bertscore=True):
        from rouge_score import rouge_scorer
        from nltk.translate.bleu_score import SmoothingFunction
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        self.smooth = SmoothingFunction().method1
        self.bert = None
        if with_bertscore:
            from bert_score import BERTScorer
            if device is None:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.bert = BERTScorer(lang="en", rescale_with_baseline=True, device=device)

    def rouge_l(self, hyp, ref):
        return float(self.rouge.score(ref, hyp)["rougeL"].fmeasure)

    def bleu(self, hyp, ref):
        from nltk.translate.bleu_score import sentence_bleu
        if not hyp.split() or not ref.split():
            return 0.0
        return float(sentence_bleu([ref.split()], hyp.split(), smoothing_function=self.smooth))

    def bertscore(self, hyps, refs, batch_size=16):
        if self.bert is None:
            return [float("nan")] * len(hyps)
        _, _, f1 = self.bert.score(hyps, refs, batch_size=batch_size)
        return [float(x) for x in f1.tolist()]

    def score_all(self, hyps, refs):
        bs = self.bertscore(hyps, refs)
        return [{"rougeL": self.rouge_l(h, r), "bleu": self.bleu(h, r), "bertscore": b}
                for h, r, b in zip(hyps, refs, bs)]
