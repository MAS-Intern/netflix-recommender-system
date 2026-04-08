# Netflix Recommender System

## Overview
Build a movie recommender system based on demographic, content, and collaborative filtering to enhance user engagement. This project implements multiple recommendation strategies to provide personalized movie suggestions.

## Tech Stack
- Python
- Pandas
- Matplotlib
- NumPy
- Scikit-learn
- Seaborn

## Project Structure
```
netflix-recommender-system/
├── notebooks/          # Jupyter notebooks with analysis
├── data/              # Dataset files
├── src/               # Source code for recommendation engine
├── models/            # Trained model files
├── visualizations/    # Generated charts and graphs
└── README.md          # This file
```

## Key Features
- **Content-Based Filtering**: Recommend movies based on similarity to user's viewing history
- **Collaborative Filtering**: Leverage user-item interactions for personalized recommendations
- **Demographic Filtering**: General recommendations based on popular trends
- **Hybrid Approach**: Combine multiple strategies for improved accuracy

## Recommendation Methods

### 1. Content-Based Filtering
- Uses movie metadata (genre, cast, director, keywords)
- TF-IDF vectorization for text features
- Cosine similarity for measuring movie similarity

### 2. Collaborative Filtering
- User-based collaborative filtering
- Item-based collaborative filtering
- Matrix factorization using SVD

### 3. Hybrid System
- Weighted combination of multiple approaches
- Context-aware recommendations
- Cold start problem handling

## Installation

```bash
# Clone the repository
git clone https://github.com/MAS-Intern/netflix-recommender-system.git
cd netflix-recommender-system

# Install dependencies
pip install -r requirements.txt
```

## Usage

```python
from src.recommender import NetflixRecommender

# Initialize recommender system
recommender = NetflixRecommender(data_path='data/netflix_titles.csv')

# Get content-based recommendations
content_recs = recommender.content_based_recommendations(movie_title='The Office')

# Get collaborative filtering recommendations
collab_recs = recommender.collaborative_recommendations(user_id=123)

# Get hybrid recommendations
hybrid_recs = recommender.hybrid_recommendations(user_id=123, movie_title='Stranger Things')
```

## Model Performance
- **Content-Based**: Achieves high precision for niche preferences
- **Collaborative Filtering**: Better at discovering serendipitous recommendations
- **Hybrid Model**: 15-20% improvement in recommendation diversity

## Dataset
The dataset contains Netflix catalog information including:
- Show ID, Type, Title, Director, Cast
- Country, Date Added, Release Year
- Rating, Duration, Listed In (genres)
- Description

## Business Impact
- **User Engagement**: Personalized recommendations increase watch time
- **Content Discovery**: Helps users find relevant content in large catalogs
- **Retention**: Better user experience leads to higher subscription renewal rates

## Future Enhancements
- Deep learning-based recommendations using neural collaborative filtering
- Real-time recommendation updates
- Integration with user rating feedback loop
- A/B testing framework for recommendation strategies

## Contributors
- MAS Internship Program

## License
This project is part of the MAS (Mentor Aspire System) educational program.
