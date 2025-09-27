import pandas as pd
import numpy as np
import random
from datetime import datetime

def generate_sample_data(num_users=1000, num_courses=200):
    """Generate sample data for the recommendation system"""
    
    # Course categories
    categories = ['Programming', 'Data Science', 'Web Development', 'Machine Learning', 
                 'Business', 'Design', 'Marketing', 'Mathematics', 'Physics', 'Biology']
    
    # Difficulty levels
    difficulties = ['Beginner', 'Intermediate', 'Advanced']
    
    # Generate courses
    courses = []
    for i in range(num_courses):
        course = {
            'course_id': i + 1,
            'title': f'Course {i+1}',
            'category': random.choice(categories),
            'difficulty': random.choice(difficulties),
            'duration_hours': random.randint(1, 50),
            'rating': round(random.uniform(3.0, 5.0), 1),
            'price': round(random.uniform(0, 200), 2),
            'instructor': f'Instructor {random.randint(1, 50)}'
        }
        courses.append(course)
    
    courses_df = pd.DataFrame(courses)
    
    # Generate user interactions (ratings)
    interactions = []
    for user_id in range(1, num_users + 1):
        # Each user rates 5-20 random courses
        num_ratings = random.randint(5, 20)
        rated_courses = random.sample(range(1, num_courses + 1), num_ratings)
        
        for course_id in rated_courses:
            # Users tend to rate courses in their preferred categories higher
            course_category = courses_df[courses_df['course_id'] == course_id]['category'].values[0]
            user_preference = random.choice(categories)  # Simulate user preference
            
            if course_category == user_preference:
                rating = random.choices([4, 5], weights=[0.3, 0.7])[0]
            else:
                rating = random.choices([1, 2, 3, 4, 5], weights=[0.1, 0.2, 0.4, 0.2, 0.1])[0]
            
            interaction = {
                'user_id': user_id,
                'course_id': course_id,
                'rating': rating,
                'timestamp': datetime(2023, random.randint(1, 12), random.randint(1, 28))
            }
            interactions.append(interaction)
    
    interactions_df = pd.DataFrame(interactions)
    
    # Save to CSV files
    courses_df.to_csv('courses.csv', index=False)
    interactions_df.to_csv('user_interactions.csv', index=False)
    
    print(f"Generated {len(courses_df)} courses and {len(interactions_df)} user interactions")
    return courses_df, interactions_df

if __name__ == "__main__":
    generate_sample_data()