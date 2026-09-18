```python
import pandas as pd
df = pd.read_csv(r"C:\Users\ZAWAR ALI KHAN\Downloads\resume_screening_data.csv")
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Candidate_ID</th>
      <th>Candidate_Name</th>
      <th>Applied_Role</th>
      <th>Match_Score_Percentage</th>
      <th>Experience_Months</th>
      <th>Skills_Extracted</th>
      <th>Screening_Status</th>
      <th>Application_Date</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>CAN-1000</td>
      <td>Amina Khan</td>
      <td>UI/UX Design Intern</td>
      <td>85.3</td>
      <td>7</td>
      <td>Prototyping, Wireframing, Illustrator, Figma, ...</td>
      <td>Shortlisted</td>
      <td>19/08/2026</td>
    </tr>
    <tr>
      <th>1</th>
      <td>CAN-1001</td>
      <td>Zainab Ahmed</td>
      <td>Web Development Intern</td>
      <td>85.4</td>
      <td>6</td>
      <td>SQL, MongoDB, JavaScript, React, Git, Java</td>
      <td>Shortlisted</td>
      <td>23/08/2026</td>
    </tr>
    <tr>
      <th>2</th>
      <td>CAN-1002</td>
      <td>Bilal Siddiqui</td>
      <td>UI/UX Design Intern</td>
      <td>65.3</td>
      <td>4</td>
      <td>Figma, Wireframing, Illustrator, Prototyping</td>
      <td>Under Review</td>
      <td>11/08/2026</td>
    </tr>
    <tr>
      <th>3</th>
      <td>CAN-1003</td>
      <td>Hamza Ali</td>
      <td>Web Development Intern</td>
      <td>87.8</td>
      <td>8</td>
      <td>HTML, Java, TypeScript, Git, MongoDB</td>
      <td>Shortlisted</td>
      <td>12/08/2026</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CAN-1004</td>
      <td>Ayesha Malik</td>
      <td>UI/UX Design Intern</td>
      <td>79.4</td>
      <td>5</td>
      <td>Framer, Adobe XD, Prototyping, Figma</td>
      <td>Under Review</td>
      <td>18/08/2026</td>
    </tr>
  </tbody>
</table>
</div>




```python
import os
import io
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize the spaCy language processor
nlp = spacy.load("en_core_web_sm")
print(" NLP Model loaded successfully!")

```

     NLP Model loaded successfully!
    


```python
# 💡 Change the values on the right to match your exact CSV column headers:
NAME_COLUMN = "Candidate_Name"
SKILLS_COLUMN = "Skills_Extracted"
ROLE_COLUMN = "Applied_Role"

print(" Column mapping complete!")

```

     Column mapping complete!
    


```python
def preprocess_text(text):
    if pd.isna(text):
        return ""
    doc = nlp(str(text).lower())
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.text.strip()
    ]
    return " ".join(tokens)


def match_my_data(data_frame, job_description, total_results=5):
    # Standardize data inputs
    cleaned_resumes = (
        data_frame[SKILLS_COLUMN].apply(preprocess_text).tolist()
    )
    cleaned_jd = preprocess_text(job_description)

    # Initialize TF-IDF Vectorizer matrix
    vectorizer = TfidfVectorizer()
    all_texts = cleaned_resumes + [cleaned_jd]
    tfidf_matrix = vectorizer.fit_transform(all_texts)

  
    similarity_scores = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1])

    
    results_df = data_frame.copy()
    results_df["Calculated_Match_Score"] = (
        similarity_scores.flatten() * 100
    ).round(2)

    return results_df.sort_values(
        by="Calculated_Match_Score", ascending=False
    ).head(total_results)


print(" Pipeline algorithm configured for your dataset!")

```

     Pipeline algorithm configured for your dataset!
    


```python
#  Write out the exact skills you want to search for right now:
target_job_criteria = "Looking for someone experienced with Python, SQL databases, and data analysis pipelines."

# Execute match sequence
my_top_matches = match_my_data(df, target_job_criteria, total_results=5)

print(f" TOP MATCHING CANDIDATES FOUND FROM YOUR DATA:\n")
display(
    my_top_matches[
        [
            "Candidate_ID",
            NAME_COLUMN,
            ROLE_COLUMN,
            SKILLS_COLUMN,
            "Calculated_Match_Score",
        ]
    ]
)

```

     TOP MATCHING CANDIDATES FOUND FROM YOUR DATA:
    
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Candidate_ID</th>
      <th>Candidate_Name</th>
      <th>Applied_Role</th>
      <th>Skills_Extracted</th>
      <th>Calculated_Match_Score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>51</th>
      <td>CAN-1051</td>
      <td>Sandra Scott</td>
      <td>Web Development Intern</td>
      <td>R, Data Analysis, Statistics</td>
      <td>30.17</td>
    </tr>
    <tr>
      <th>84</th>
      <td>CAN-1084</td>
      <td>Eric Peterson</td>
      <td>Data Science Intern</td>
      <td>Tableau, Python, Data Analysis, Machine Learning</td>
      <td>29.88</td>
    </tr>
    <tr>
      <th>24</th>
      <td>CAN-1024</td>
      <td>Emily Davis</td>
      <td>Data Science Intern</td>
      <td>Machine Learning, R, Statistics, Pandas, Data ...</td>
      <td>29.83</td>
    </tr>
    <tr>
      <th>96</th>
      <td>CAN-1096</td>
      <td>Brandon Ross</td>
      <td>Data Science Intern</td>
      <td>SQL, Data Analysis, Statistics, Scikit-Learn</td>
      <td>28.86</td>
    </tr>
    <tr>
      <th>41</th>
      <td>CAN-1041</td>
      <td>Lisa Lee</td>
      <td>Data Science Intern</td>
      <td>Power BI, Tableau, Data Analysis, SQL</td>
      <td>28.53</td>
    </tr>
  </tbody>
</table>
</div>



```python

```
