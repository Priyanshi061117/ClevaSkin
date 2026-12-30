# ClevaSkin – AI-Powered Skincare Recommendation System

ClevaSkin is an AI-powered skincare decision-support application designed to help users make more informed skincare choices through personalized product suitability assessment, ingredient analysis, and explainable recommendations.

The system combines machine learning, Explainable AI (XAI), and Retrieval-Augmented Generation (RAG) to evaluate skincare products based on user skin profiles and ingredient-related suitability information.

## Features

- **Personalized Skincare Assessment:** Evaluates product suitability based on a user's skin profile and preferences.
- **Product Recommendations:** Identifies skincare products that may be suitable for individual users.
- **Ingredient & Allergen Screening:** Helps users identify ingredients that may be unsuitable based on their profile.
- **Explainable AI:** Uses SHAP to provide insights into the features influencing machine learning predictions.
- **Ingredient Explanations:** Uses a RAG pipeline to retrieve relevant ingredient information and generate contextual explanations.
- **Skincare Routine Generation:** Supports personalized skincare routine recommendations.
- **User Profiles & Assessment History:** Allows users to manage their profiles and review previous assessments.

## System Architecture

ClevaSkin follows a full-stack architecture consisting of a React frontend, FastAPI backend, MySQL database, machine learning inference pipeline, and RAG-based ingredient knowledge retrieval.

The machine learning component uses a Random Forest classifier for product suitability prediction. SHAP is integrated for model interpretability, while the RAG pipeline uses FAISS-based vector retrieval, sentence embeddings, and Llama 3.2 for ingredient-related explanations.

## Machine Learning

The project includes:

- Random Forest classification for product suitability prediction.
- Comparative evaluation of machine learning models.
- Feature engineering for skincare product and user-profile data.
- SHAP-based local and global model interpretability.
- A deep learning experiment using an MLP neural network.
- RAG-based retrieval evaluation and embedding-model experiments.

The reported classification performance is based on the project's held-out evaluation data. Predictions are intended for decision support and are not clinical diagnoses.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, Vite |
| Backend | Python, FastAPI |
| Database | MySQL |
| Machine Learning | Scikit-learn, Random Forest, MLP |
| Explainable AI | SHAP |
| Retrieval-Augmented Generation | FAISS, Sentence Transformers |
| Language Model | Llama 3.2 |
| API Communication | REST API |

## Limitations

- Product suitability predictions depend on the quality and coverage of the underlying datasets.
- Ingredient information and user profiles may not capture every individual sensitivity or skin condition.
- Generated explanations are informational and may require independent verification.
- ClevaSkin is a prototype decision-support system and is not a substitute for professional dermatological advice.

## Disclaimer

ClevaSkin is developed as an academic project. It is intended for informational and educational purposes only. It does not diagnose, treat, cure, or prevent any medical condition. 

Developed as an academic machine learning and full-stack application project.

**GitHub:** [Priyanshi061117](https://github.com/Priyanshi061117)
