# Finding people at risk of diabetes

A model that flags people who should be checked for diabetes. It is a learning project, not a medical tool.

**Try it:** [diabetesriskapp.streamlit.app](https://diabetesriskapp.streamlit.app)

**Note on the online demo:** it is trained on 50 sample rows, not the full data. The results below come from the notebook, not the demo.

## Data

The Pima Indians Diabetes data (UCI, through Kaggle): 768 women of Pima Indian heritage, aged 21 or older.

## Method

1. Some measurements were recorded as zero, which is not possible (for example, blood pressure). I replaced those with the middle value of the column.
2. I added four new columns built from the originals, such as glucose multiplied by BMI.
3. I compared four models by testing each on five different splits of the data.

| Model | ROC-AUC | Accuracy | F1 score |
|---|---|---|---|
| Logistic regression | 0.846 | 0.788 | 0.659 |
| Support vector machine | 0.828 | 0.764 | 0.613 |
| Gradient boosting | 0.817 | 0.746 | 0.617 |
| Random forest | 0.815 | 0.754 | 0.620 |

Logistic regression did best. On the 154 people kept aside for testing its ROC-AUC was 0.821.

## Changing the cut-off

The model gives each person a chance from 0 to 1. With the usual cut-off of 0.50 it missed 27 of 54 people with diabetes. I lowered the cut-off to 0.26.

| | Cut-off 0.50 | Cut-off 0.26 |
|---|---|---|
| Share of cases found | 50% | 89% |
| Share of flags that were right | 57% | 61% |
| Cases missed | 27 of 54 | 6 of 54 |

I chose 0.26 using the same test group, so these results are likely too hopeful. A new group of people is needed to confirm them.

## What mattered most to the model

Number of pregnancies, glucose level and a combined score of glucose, BMI and age.

## Limits

- The data covers only one group of women, so the model may not work for others.
- It tells whether someone has diabetes now, not whether they will get it.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author

Mubarak Adesola Adedeji. [LinkedIn](https://linkedin.com/in/mubarak-adedeji-776804273), [GitHub](https://github.com/Mubydeji)

## Licence

MIT. You may use, change and build on this if you give credit.
