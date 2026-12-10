# R6 step 1: Acts never seen in training

- Acts in the index: 1084
- Acts whose text or title appeared in the training data: 914
- Acts never seen in training: 170
- Of these, eligible (not Amendment/Finance Acts, with usable passages): 99 (33 with English titles, 66 with Bangla titles)
- Eligible Acts with at least 3 usable passages: 26
- Usable passages in eligible Acts: 329

Rules: an Act counts as seen if its full title is in a training context, its short title is in a training
question or teacher answer, or one of its passages shares >= 50% of its 8-word shingles
with the training contexts/answers. Usable passages share < 30% of shingles, have >= 40
words and are not boilerplate sections. Details per Act: act_exposure.csv.
