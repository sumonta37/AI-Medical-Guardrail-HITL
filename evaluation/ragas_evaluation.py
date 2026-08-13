from datasets import Dataset

from ragas import evaluate

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

dataset = Dataset.from_dict(
{
    "question":[
        "What are the symptoms of diabetes?"
    ],

    "answer":[
        answer
    ],

    "contexts":[
        [context]
    ],

    "ground_truth":[
        "Frequent urination, fatigue and blurred vision."
    ]
}
)

result = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]
)

print(result)