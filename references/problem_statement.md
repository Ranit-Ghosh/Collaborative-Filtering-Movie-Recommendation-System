# Problem Statement - Collaborative Filtering Recommendation ( Movie Recommender )
![Project Workflow](project_workflow.png)
## 1. Problem Definition

The Movie Recommender using Collaborative Filtering task is a personalized recommendation system problem aimed at predicting user ratings and suggesting relevant movies based on collective community interaction patterns.

Because individual movie preferences span diverse genres and implicit taste profiles, simple genre matching often fails to capture nuanced user behaviors. The primary objective is to construct a Collaborative Filtering recommendation engine utilizing Matrix Factorization via Singular Value Decomposition (SVD). By decomposing a sparse User-Item interaction matrix into dense latent factor spaces, the system predicts unobserved ratings and generates top-$N$ personalized movie recommendations for both existing and newly onboarded users.

## 2. Concepts Used

- **Collaborative Filtering:** Predicting a target user's interest in an item by uncovering preference patterns across a broad community of users with similar historical behaviors.
- **User-Based vs. Item-Based Filtering:** Evaluating similarities between user taste vectors versus computing similarity metrics across item consumption vectors.
- **User-Item Interaction Matrix:** Structuring multi-user evaluation logs into a 2D matrix where rows denote individual users, columns denote unique movie titles, and cell values record explicit numeric ratings.
- **Matrix Factorization & SVD:** Decomposing high-dimensional, sparse interaction matrices into lower-rank matrices ($R≈U⋅Σ⋅V^{T}$) to capture hidden latent features across users and movies.
- **Cold-Start & New User Recommendation:** Constructing synthetic interaction vectors for new users to compute low-rank projections and generate immediate inference recommendations.

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Matrix Operations:** pandas, numpy, scipy (scipy.sparse.linalg.svds)
- **Machine Learning / Recommendation Frameworks:** scikit-learn (or surprise for SVD matrix factorization)
- **Development Environment:** Jupyter Notebook / Google Colab

## 4. Implementation Workflow

- **Import Necessary Dependencies:** Load essential libraries for matrix processing (pandas, numpy), linear algebra and sparse matrix factorization (scipy / scikit-learn), and utility frameworks.
- **Import the Dataset and Perform Initial Analysis:**
  - Read the dataset containing user interaction logs, movie metadata (Movie_ID, Movie_Title), binary genre indicators (e.g., Action, Adventure, Comedy, Drama), and explicit user ratings.
  - Conduct exploratory analysis on rating distributions, genre frequencies, sparsity levels, and user activity counts.
- **Prepare the Dataset for Modelling (Build User-Item Matrix):**
  - Pivot raw rating logs into a structured User-Item interaction matrix where rows correspond to unique user_ids, columns correspond to Movie_Titles, and cells contain ratings.
  - Address matrix sparsity by applying mean-centering or zero-filling for non-rated items.
- **Build the Collaborative Filter Model (Singular Value Decomposition - SVD):**
  - Perform SVD on the sparse User-Item matrix to factorize it into user-latent factors, singular values, and movie-latent factors.
  - Reconstruct the dense matrix via matrix multiplication of latent components to generate predicted ratings for all non-viewed movies.
- **Generate Recommendation for a New User:**
  - Accept an initial set of preferred ratings from a newly onboarded user.
  - Project the user's rating vector into the established latent factor space.
  - Rank the highest predicted movie scores to generate a personalized top-$N$ recommendation list.
