# Distributed Ads Ranking & Recommendation System

A machine learning ranking system that simulates user-ad interactions, trains a click prediction model, and recommends personalized ads using predicted ranking scores.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow
- Joblib

## Project Overview

This project simulates an ads recommendation workflow similar to systems used in advertising platforms. It generates user-ad interaction data, trains a ranking model to predict click probability, and ranks ads for each user based on predicted engagement.

## Features

- Generates 100K simulated user-ad interaction records
- Models user, ad, campaign, device, region, and category features
- Trains a click prediction model using supervised learning
- Uses predicted click probability as an ad ranking score
- Generates top-N personalized ad recommendations
- Exports recommendation results to CSV

## Pipeline

```text
Simulated User-Ad Interactions
        |
        v
Feature Engineering
        |
        v
Click Prediction Model
        |
        v
Ranking Score
        |
        v
Top-N Ad Recommendations