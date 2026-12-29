# Resume Screening System

## Project Overview
The Resume Screening System is a Python-based project that screens and ranks candidates based on their resumes and a given job description.

It extracts required skills, calculates resume similarity, identifies missing skills, and ranks candidates according to their job role suitability.

## Objective
To simplify the resume screening process by comparing candidate resumes with job requirements and identifying suitable candidates.

## Technologies Used
- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Matplotlib
- VS Code

## Project Features
- Resume text cleaning and preprocessing
- Skill extraction
- Job description analysis
- Skill matching percentage calculation
- Resume similarity scoring
- Missing skill identification
- Candidate ranking
- Best candidate identification
- Candidate comparison chart
- Export results to CSV

## Project Structure

```text
Task-3-Resume-Screening-System/
│
├── resumes/
│   ├── candidate_1.txt
│   ├── candidate_2.txt
│   └── candidate_3.txt
│
├── resume_screening.py
├── job_description.txt
├── candidate_comparison.png
├── candidate_screening_results.csv
└── README.md
```

## How It Works
1. Reads the job description.
2. Loads candidate resumes.
3. Cleans and preprocesses resume text.
4. Extracts required skills.
5. Calculates skill matching scores.
6. Identifies missing skills.
7. Calculates similarity using TF-IDF and Cosine Similarity.
8. Calculates final candidate scores.
9. Ranks candidates based on their final scores.
10. Saves results in CSV format.

## Scoring Method
The final score is calculated using:

Final Score = (Skill Match Score + Resume Similarity Score) / 2

Both scores have equal weight (50%).

## Output
The system generates:
- Candidate skill matching scores
- Resume similarity scores
- Final candidate scores
- Missing skills for each candidate
- Candidate ranking
- Best candidate details
- Candidate comparison chart
- CSV results file

## How to Run

Install the required libraries:

```bash
pip install pandas nltk scikit-learn matplotlib
```

Run the Python program:

```bash
python resume_screening.py
```

## Result
The system successfully screens three sample resumes for a Python Developer role and ranks candidates based on their matching scores.

## Conclusion
This project demonstrates how Python and NLP-based text similarity techniques can help automate basic resume screening and candidate ranking. The scores are intended as decision-support information, not as a replacement for human recruitment decisions.
