import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class CourseRecommender:
    def __init__(self):
        self.courses_df = None
        self.interactions_df = None
        self.user_course_matrix = None
        self.course_similarity = None
        self.svd_model = None
        self.tfidf_vectorizer = None
        self.course_features = None
        
    def load_data(self, courses_file='courses.csv', interactions_file='user_interactions.csv'):
        """Load course and interaction data"""
        try:
            self.courses_df = pd.read_csv(courses_file)
            self.interactions_df = pd.read_csv(interactions_file)
            print("Data loaded successfully!")
        except FileNotFoundError:
            print("Data files not found. Please run generate_sample_data.py first.")
            return False
        return True
    
    def preprocess_data(self):
        """Preprocess the data and create matrices"""
        # Create user-course rating matrix
        self.user_course_matrix = self.interactions_df.pivot_table(
            index='user_id', 
            columns='course_id', 
            values='rating', 
            fill_value=0
        )
        
        # Create course features using TF-IDF
        self.courses_df['features'] = (
            self.courses_df['category'] + ' ' + 
            self.courses_df['difficulty'] + ' ' + 
            self.courses_df['title']
        )
        
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.course_features = self.tfidf_vectorizer.fit_transform(self.courses_df['features'])
        
        # Calculate course similarity based on content
        self.course_similarity = cosine_similarity(self.course_features)
        
        # Train SVD model for collaborative filtering
        self.svd_model = TruncatedSVD(n_components=50, random_state=42)
        user_features = self.svd_model.fit_transform(self.user_course_matrix)
        
        print("Data preprocessing completed!")
    
    def content_based_recommendations(self, course_id, n_recommendations=5):
        """Get content-based recommendations for a course"""
        if self.course_similarity is None:
            self.preprocess_data()
        
        course_idx = self.courses_df[self.courses_df['course_id'] == course_id].index[0]
        similarity_scores = list(enumerate(self.course_similarity[course_idx]))
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N similar courses (excluding the input course itself)
        similar_courses = []
        for i, score in similarity_scores[1:n_recommendations+1]:
            course_info = self.courses_df.iloc[i].to_dict()
            course_info['similarity_score'] = score
            similar_courses.append(course_info)
        
        return similar_courses
    
    def collaborative_filtering_recommendations(self, user_id, n_recommendations=5):
        """Get collaborative filtering recommendations for a user"""
        if user_id not in self.user_course_matrix.index:
            return self.get_popular_courses(n_recommendations)
        
        user_ratings = self.user_course_matrix.loc[user_id].values
        user_predicted_ratings = self.svd_model.inverse_transform(
            self.svd_model.transform([user_ratings])
        )[0]
        
        # Get courses not yet rated by user
        rated_courses = set(self.interactions_df[
            self.interactions_df['user_id'] == user_id
        ]['course_id'])
        
        all_courses = set(self.courses_df['course_id'])
        unrated_courses = all_courses - rated_courses
        
        # Predict ratings for unrated courses
        recommendations = []
        for course_id in unrated_courses:
            if course_id in self.user_course_matrix.columns:
                course_idx = list(self.user_course_matrix.columns).index(course_id)
                predicted_rating = user_predicted_ratings[course_idx]
                
                course_info = self.courses_df[
                    self.courses_df['course_id'] == course_id
                ].iloc[0].to_dict()
                course_info['predicted_rating'] = predicted_rating
                recommendations.append(course_info)
        
        # Sort by predicted rating and return top N
        recommendations.sort(key=lambda x: x['predicted_rating'], reverse=True)
        return recommendations[:n_recommendations]
    
    def hybrid_recommendations(self, user_id=None, course_id=None, n_recommendations=10):
        """Hybrid recommendation combining content-based and collaborative filtering"""
        recommendations = []
        
        if user_id is not None:
            # Get collaborative filtering recommendations
            cf_recs = self.collaborative_filtering_recommendations(user_id, n_recommendations//2)
            recommendations.extend(cf_recs)
        
        if course_id is not None:
            # Get content-based recommendations
            cb_recs = self.content_based_recommendations(course_id, n_recommendations//2)
            recommendations.extend(cb_recs)
        
        # If no specific input, get popular courses
        if not recommendations:
            recommendations = self.get_popular_courses(n_recommendations)
        
        # Remove duplicates and return
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            rec_id = rec['course_id']
            if rec_id not in seen:
                seen.add(rec_id)
                unique_recommendations.append(rec)
        
        return unique_recommendations[:n_recommendations]
    
    def get_popular_courses(self, n_recommendations=5):
        """Get most popular courses based on ratings and number of reviews"""
        course_stats = self.interactions_df.groupby('course_id').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        course_stats.columns = ['course_id', 'avg_rating', 'num_ratings']
        
        # Calculate popularity score (weighted average)
        min_ratings = course_stats['num_ratings'].min()
        max_ratings = course_stats['num_ratings'].max()
        
        course_stats['popularity_score'] = (
            course_stats['avg_rating'] * 0.7 + 
            ((course_stats['num_ratings'] - min_ratings) / (max_ratings - min_ratings)) * 0.3
        )
        
        popular_courses = course_stats.sort_values('popularity_score', ascending=False)
        popular_courses = popular_courses.merge(self.courses_df, on='course_id')
        
        return popular_courses.head(n_recommendations).to_dict('records')
    
    def search_courses(self, query, category=None, difficulty=None, max_results=5):
        """Search courses based on query and filters"""
        results = self.courses_df.copy()
        
        # Text search in title and category
        if query:
            mask = (results['title'].str.contains(query, case=False)) | \
                   (results['category'].str.contains(query, case=False))
            results = results[mask]
        
        # Apply filters
        if category:
            results = results[results['category'] == category]
        if difficulty:
            results = results[results['difficulty'] == difficulty]
        
        return results.head(max_results).to_dict('records')
    
    def save_model(self, filename='course_recommender.joblib'):
        """Save the trained model"""
        model_data = {
            'svd_model': self.svd_model,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'course_similarity': self.course_similarity,
            'user_course_matrix': self.user_course_matrix
        }
        joblib.dump(model_data, filename)
        print(f"Model saved as {filename}")
    
    def load_model(self, filename='course_recommender.joblib'):
        """Load a trained model"""
        try:
            model_data = joblib.load(filename)
            self.svd_model = model_data['svd_model']
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.course_similarity = model_data['course_similarity']
            self.user_course_matrix = model_data['user_course_matrix']
            print(f"Model loaded from {filename}")
        except FileNotFoundError:
            print("Model file not found. Please train the model first.")

def main():
    """Main function to demonstrate the recommender system"""
    recommender = CourseRecommender()
    
    # Load and preprocess data
    if recommender.load_data():
        recommender.preprocess_data()
        
        # Demonstrate different recommendation types
        print("\n" + "="*50)
        print("COURSE RECOMMENDATION SYSTEM DEMO")
        print("="*50)
        
        # Popular courses
        print("\n1. Most Popular Courses:")
        popular = recommender.get_popular_courses(3)
        for i, course in enumerate(popular, 1):
            print(f"{i}. {course['title']} - {course['category']} ({course['rating']}⭐)")
        
        # Content-based recommendations
        print("\n2. Content-Based Recommendations (similar to Course 1):")
        content_based = recommender.content_based_recommendations(1, 3)
        for i, course in enumerate(content_based, 1):
            print(f"{i}. {course['title']} - {course['category']} (Similarity: {course['similarity_score']:.3f})")
        
        # Collaborative filtering recommendations
        print("\n3. Collaborative Filtering Recommendations (for User 1):")
        collaborative = recommender.collaborative_filtering_recommendations(1, 3)
        for i, course in enumerate(collaborative, 1):
            print(f"{i}. {course['title']} - {course['category']} (Predicted Rating: {course['predicted_rating']:.2f})")
        
        # Hybrid recommendations
        print("\n4. Hybrid Recommendations (for User 1 based on Course 1):")
        hybrid = recommender.hybrid_recommendations(user_id=1, course_id=1, n_recommendations=3)
        for i, course in enumerate(hybrid, 1):
            print(f"{i}. {course['title']} - {course['category']}")
        
        # Save the model
        recommender.save_model()

if __name__ == "__main__":
    main()