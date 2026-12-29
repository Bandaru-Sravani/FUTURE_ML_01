# Import required libraries

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read job description from text file

with open("job_description.txt", "r") as file:
    job_description = file.read()

print("Job Description:")
print(job_description)

# Read all candidate resumes

resume_folder = "resumes"

candidate_files = [
    "candidate_1.txt",
    "candidate_2.txt",
    "candidate_3.txt"
]

resumes = []

for file_name in candidate_files:

    with open(f"{resume_folder}/{file_name}", "r") as file:
        resume_text = file.read()

    resumes.append(resume_text)

print("\nCandidate Resumes Loaded:", len(resumes))

# Function to clean resume text

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text

# Clean all candidate resumes

cleaned_resumes = []

for resume in resumes:

    cleaned_text = clean_text(resume)

    cleaned_resumes.append(cleaned_text)

print("\nResumes Cleaned Successfully!")
print("Total Cleaned Resumes:", len(cleaned_resumes))

# Extract required skills from job description

required_skills = [
    "python",
    "sql",
    "html",
    "css",
    "javascript",
    "django",
    "flask",
    "rest api",
    "git",
    "machine learning"
]

print("\nRequired Skills:")
print(required_skills)

# Extract matching skills from candidate resumes

candidate_skills = []

for resume in cleaned_resumes:

    skills = []

    for skill in required_skills:

        if skill in resume:
            skills.append(skill)

    candidate_skills.append(skills)

for i in range(len(candidate_skills)):

    print(f"\nCandidate {i + 1} Skills:")
    print(candidate_skills[i])

# Calculate skill matching percentage

matching_scores = []

for skills in candidate_skills:

    score = (len(skills) / len(required_skills)) * 100

    matching_scores.append(score)

for i in range(len(matching_scores)):

    print(f"\nCandidate {i + 1} Matching Score: {matching_scores[i]:.2f}%")

# Identify missing skills for each candidate

for i in range(len(candidate_skills)):

    missing_skills = []

    for skill in required_skills:

        if skill not in candidate_skills[i]:
            missing_skills.append(skill)

    print(f"\nCandidate {i + 1} Missing Skills:")
    print(missing_skills)

# Calculate similarity between job description and resumes

vectorizer = TfidfVectorizer()

all_text = [job_description] + resumes

matrix = vectorizer.fit_transform(all_text)

similarity = cosine_similarity(matrix[0:1], matrix[1:])

print("\nResume Similarity Scores:")

for i in range(3):
    print(f"Candidate {i + 1}: {similarity[0][i] * 100:.2f}%")

# Calculate final candidate scores

final_scores = []

for i in range(3):

    score = (matching_scores[i] + similarity[0][i] * 100) / 2

    final_scores.append(score)

    print(f"Candidate {i + 1} Final Score: {score:.2f}%")

# Rank candidates based on final scores

ranking = sorted(final_scores, reverse=True)

print("\nCandidate Ranking:")

for i in range(3):

    position = final_scores.index(ranking[i])

    print(f"{i + 1}. Candidate {position + 1} - {ranking[i]:.2f}%")    

# Display Candidate Results in a Table

results = {
    "Candidate": ["Candidate 1", "Candidate 2", "Candidate 3"],
    "Skill Match": matching_scores,
    "Similarity Score": similarity[0] * 100,
    "Final Score": final_scores
}

df = pd.DataFrame(results)

print("\nFinal Candidate Results:")
print(df.round(2))

# Add Missing Skills to Results Table

missing_skills_list = []

for skills in candidate_skills:

    missing = []

    for skill in required_skills:

        if skill not in skills:
            missing.append(skill)

    missing_skills_list.append(", ".join(missing) if missing else "None")

results["Missing Skills"] = missing_skills_list

df = pd.DataFrame(results)
print("\nUpdated Candidate Results:")

print(df.round(2))

# Candidate Comparison Chart

plt.bar(results["Candidate"], results["Final Score"])

plt.title("Candidate Final Score Comparison")
plt.xlabel("Candidates")
plt.ylabel("Final Score (%)")
plt.savefig("candidate_comparison.png")

plt.show()

# Display Best Candidate

best_score = max(final_scores)

best_candidate = final_scores.index(best_score)

print("\nBest Candidate:")
print("Candidate:", best_candidate + 1)
print("Final Score:", round(best_score, 2), "%")

# Save Candidate Results

df.to_csv("candidate_screening_results.csv", index=False)

print("\nCandidate Results Saved Successfully!")

