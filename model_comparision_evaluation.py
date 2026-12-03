import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score,roc_auc_score,f1_score
from sklearn.impute import SimpleImputer

print("=== LOADING AND PREPARING DATA ===")
df=sns.load_dataset("titanic")
features=['pclass','age','sibsp','parch','fare']
target="survived"
x=df[features]
y=df[target]

imputer=SimpleImputer(strategy='median')
x=pd.DataFrame(imputer.fit_transform(x), columns=x.columns)

print("=== TRAIN/TEST SPLIT ===")
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42)
print(f"Training set size: {x_train.shape[0]} rows | Testing set size: {x_test.shape[0]} rows")

models={"1.Baseline (Majority Class)": DummyClassifier(strategy="most_frequent"),
        "2. Decision Tree (Depth=3)" :DecisionTreeClassifier(max_depth=3, random_state=42),
        "3.Logistic Regression " :LogisticRegression(max_iter=1000,random_state=42)
        }

results=[]
for name,model in models.items():
    model.fit(x_train,y_train)

    predictions=model.predict(x_test)

    if hasattr(model,"predict_proba"):
        probs=model.predict_proba(x_test)[:,1]
        roc_auc=roc_auc_score(y_test,probs)

    else:
        roc_auc=None

    #Calculate Metrics
    accuracy=accuracy_score(y_test,predictions)
    precision=precision_score(y_test,predictions,zero_division=0)
    recall=recall_score(y_test,predictions)
    f1=f1_score(y_test,predictions)

    results.append({
        "Model":name,
        "Accuracy":round(accuracy,4),
        "Precision":round(precision,4),
        "Recall":round(recall,4),
        "F1-Score":round(f1,4),
        "ROC-AUC":round(roc_auc,4) if roc_auc else "N/A"
        })
print("\n=== MODEL COMPARISION TABLE ===")
results_df=pd.DataFrame(results)
print(results_df)
