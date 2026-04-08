"""
Netflix Recommender System - Multiple Recommendation Strategies
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class NetflixRecommender:
    """Netflix Movie Recommender System"""
    
    def __init__(self, data_path):
        """Initialize the recommender system"""
        self.data = pd.read_csv(data_path)
        self._preprocess_data()
        self._build_tfidf_matrix()
    
    def _preprocess_data(self):
        """Clean and preprocess the data"""
        # Fill missing values
        self.data['cast'] = self.data['cast'].fillna('')
        self.data['director'] = self.data['director'].fillna('')
        self.data['listed_in'] = self.data['listed_in'].fillna('')
        self.data['description'] = self.data['description'].fillna('')
        
        # Create combined features
        self.data['combined_features'] = (
            self.data['listed_in'] + ' ' + 
            self.data['description'] + ' ' + 
            self.data['cast'].apply(lambda x: ' '.join(x.split()[:10])) + ' ' +
            self.data['director']
        )
    
    def _build_tfidf_matrix(self):
        """Build TF-IDF matrix for content-based filtering"""
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.data['combined_features'])
        
        # Compute cosine similarity matrix
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
    
    def content_based_recommendations(self, title, top_n=10):
        """
        Get content-based recommendations
        
        Parameters:
        title: str - Movie/show title to base recommendations on
        top_n: int - Number of recommendations to return
        
        Returns:
        DataFrame - Top recommended movies/shows
        """
        # Get movie index
        idx = self.data[self.data['title'] == title].index[0]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort movies based on similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N movies (excluding the input movie)
        top_indices = [i[0] for i in sim_scores[1:top_n+1]]
        
        recommendations = self.data.iloc[top_indices][['title', 'type', 'listed_in', 'description']]
        recommendations['similarity_score'] = [self.cosine_sim[idx][i] for i in top_indices]
        
        return recommendations.reset_index(drop=True)
    
    def get_similar_movies(self, title, top_n=10):
        """Get most similar movies based on content similarity"""
        return self.content_based_recommendations(title, top_n)
    
    def search_movie(self, query):
        """Search for a movie by title"""
        matches = self.data[self.data['title'].str.contains(query, case=False, na=False)]
        return matches[['title', 'type', 'director', 'listed_in']]
    
    def get_movie_info(self, title):
        """Get detailed information about a movie/show"""
        movie = self.data[self.data['title'] == title]
        if movie.empty:
            return None
        return movie.iloc[0]
    
    def get_recommendations_by_genre(self, genre, top_n=10):
        """Get recommendations by genre"""
        genre_movies = self.data[self.data['listed_in'].str.contains(genre, case=False, na=False)]
        return genre_movies.sample(min(top_n, len(genre_movies)))[['title', 'type', 'listed_in']]
    
    def analyze_catalog(self):
        """Analyze the Netflix catalog"""
        stats = {
            'total_titles': len(self.data),
            'movies': len(self.data[self.data['type'] == 'Movie']),
            'shows': len(self.data[self.data['type'] == 'TV Show']),
            'top_directors': self.data['director'].value_counts().head(10),
            'top_genres': self.data['listed_in'].value_counts().head(10),
            'year_distribution': self.data['release_year'].value_counts().sort_index()
        }
        return stats
