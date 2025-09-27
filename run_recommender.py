#!/usr/bin/env python3
"""
Script to run the complete course recommendation system
"""

import os
import sys
from generate_sample_data import generate_sample_data
from course_recommender import CourseRecommender

def main():
    print("Setting up Course Recommendation System...")
    
    # Check if data exists, if not generate it
    if not os.path.exists('courses.csv') or not os.path.exists('user_interactions.csv'):
        print("Generating sample data...")
        generate_sample_data(num_users=500, num_courses=100)
    
    # Initialize and run recommender
    recommender = CourseRecommender()
    
    if recommender.load_data():
        print("Preprocessing data and training models...")
        recommender.preprocess_data()
        
        # Interactive demo
        while True:
            print("\n" + "="*60)
            print("COURSE RECOMMENDATION SYSTEM")
            print("="*60)
            print("1. Get popular courses")
            print("2. Get similar courses (content-based)")
            print("3. Get personalized recommendations (collaborative filtering)")
            print("4. Get hybrid recommendations")
            print("5. Search courses")
            print("6. Exit")
            
            choice = input("\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                n = int(input("Number of recommendations: ") or 5)
                recommendations = recommender.get_popular_courses(n)
                print(f"\nTop {n} Popular Courses:")
                for i, course in enumerate(recommendations, 1):
                    print(f"{i}. {course['title']} - {course['category']} ({course['rating']}⭐) - ${course['price']}")
            
            elif choice == '2':
                course_id = int(input("Enter course ID: "))
                n = int(input("Number of recommendations: ") or 5)
                recommendations = recommender.content_based_recommendations(course_id, n)
                print(f"\nCourses similar to Course {course_id}:")
                for i, course in enumerate(recommendations, 1):
                    print(f"{i}. {course['title']} - {course['category']} (Similarity: {course['similarity_score']:.3f})")
            
            elif choice == '3':
                user_id = int(input("Enter user ID: "))
                n = int(input("Number of recommendations: ") or 5)
                recommendations = recommender.collaborative_filtering_recommendations(user_id, n)
                print(f"\nPersonalized recommendations for User {user_id}:")
                for i, course in enumerate(recommendations, 1):
                    pred_rating = course.get('predicted_rating', 'N/A')
                    print(f"{i}. {course['title']} - {course['category']} (Predicted Rating: {pred_rating:.2f})")
            
            elif choice == '4':
                user_id = input("Enter user ID (press Enter to skip): ")
                course_id = input("Enter course ID (press Enter to skip): ")
                n = int(input("Number of recommendations: ") or 5)
                
                user_id = int(user_id) if user_id else None
                course_id = int(course_id) if course_id else None
                
                recommendations = recommender.hybrid_recommendations(user_id, course_id, n)
                print(f"\nHybrid Recommendations:")
                for i, course in enumerate(recommendations, 1):
                    print(f"{i}. {course['title']} - {course['category']} - {course['difficulty']}")
            
            elif choice == '5':
                query = input("Enter search query: ")
                category = input("Enter category (optional): ") or None
                difficulty = input("Enter difficulty (optional): ") or None
                
                results = recommender.search_courses(query, category, difficulty)
                print(f"\nSearch Results:")
                for i, course in enumerate(results, 1):
                    print(f"{i}. {course['title']} - {course['category']} - {course['difficulty']}")
            
            elif choice == '6':
                print("Saving model and exiting...")
                recommender.save_model()
                break
            
            else:
                print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()