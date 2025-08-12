# Machine Learning Lab Practicals

This repository contains the practical work completed during the Machine Learning Lab course at **Indian Institute of Information Technology, Nagpur** for the 5th Semester.

**Student:** BT23CSD041  
**Course:** Machine Learning Lab  
**Institution:** IIIT Nagpur  
**Semester:** 5th Semester (July-August 2025)

## 📁 Repository Structure

```
ML Lab Practicals/
├── Lab - 01 (28th July, 2025)/          # Data Analysis & Preprocessing
├── Lab - 02 (4th August, 2025)/         # Find-S Algorithm Implementation
├── Lab - 03 (4th August, 2025)/         # Candidate Elimination Algorithm
├── Lab - 04 (11th August, 2025)/        # Regression Algorithms
├── .gitignore                           # Git ignore file
├── requirements.txt                     # Python dependencies
└── README.md                            # This file
```

## 🎯 Lab Overview

| Lab                                                   | Date            | Topic                         | Key Concepts                                                                    |
| ----------------------------------------------------- | --------------- | ----------------------------- | ------------------------------------------------------------------------------- |
| [Lab 01](<./Lab%20-%2001%20(28th%20July,%202025)/>)   | July 28, 2025   | Data Analysis & Preprocessing | EDA, visualization, Heart disease dataset                                       |
| [Lab 02](<./Lab%20-%2002%20(4th%20August,%202025)/>)  | August 4, 2025  | Find-S Algorithm              | Machine learning algorithms, hypothesis space                                   |
| [Lab 03](<./Lab%20-%2003%20(4th%20August,%202025)/>)  | August 4, 2025  | Candidate Elimination         | Version space, concept learning                                                 |
| [Lab 04](<./Lab%20-%2004%20(11th%20August,%202025)/>) | August 11, 2025 | Regression Analysis           | Linear regression, multiple regression, ridge regression, polynomial regression |

## 🛠️ Technologies Used

- **Python** - Primary programming language
- **Jupyter Notebook** - Interactive development environment
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Data visualization
- **Scikit-learn** - Machine learning library
- **Statsmodels** - Statistical modeling

## 📊 Datasets Used

1. **Heart Disease Dataset** (`Heart.csv`) - Medical data for cardiovascular disease prediction
2. **EnjoySport Dataset** (`enjoysport.csv`) - Concept learning dataset
3. **Smily Dataset** (`smily.csv`) - Additional dataset for algorithm testing
4. **NBA Franchise Dataset** - NBA franchise values and revenues
5. **MLB Franchise Dataset** - MLB franchise values and revenues
6. **Oil and Gasoline Prices Dataset** - Historical oil and gasoline prices

## 🔍 Key Learning Outcomes

- Understanding fundamental machine learning concepts
- Implementation of basic ML algorithms from scratch
- Data preprocessing and exploratory data analysis
- Concept learning and hypothesis space exploration
- Version space computation using Candidate Elimination
- Regression analysis and interpretation
- Model evaluation and validation techniques

## 📝 Assignment Structure

Each lab contains:

- **Jupyter Notebook** (`Assignment_#X_BT23CSD041.ipynb`) - Complete implementation
- **Dataset files** - Required data files for analysis
- **Task documentation** - Lab requirements and instructions
- **Individual README** - Detailed explanation of each lab

## 🚀 Getting Started

1. Clone this repository
2. Install required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   Or install manually:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter statsmodels
   ```
3. Navigate to any lab directory
4. Open the Jupyter notebook file
5. Run the cells sequentially

## 📈 Progress Tracking

- [x] Lab 01 - Data Analysis & Preprocessing ✅
- [x] Lab 02 - Find-S Algorithm Implementation ✅
- [x] Lab 03 - Candidate Elimination Algorithm ✅
- [x] Lab 04 - Regression Analysis on Real-World Datasets ✅

## 🤝 Contributing

This is an academic project for coursework. Each implementation follows the lab requirements and demonstrates understanding of core ML concepts.

## 📄 License

This project is part of academic coursework at IIIT Nagpur. All implementations are for educational purposes.

---

**Note:** This repository serves as a proof of work for the Machine Learning Lab course, demonstrating practical implementation of fundamental ML algorithms and data analysis techniques.

## Lab 01: Data Analysis & Preprocessing

**Aim:**
To perform comprehensive exploratory data analysis (EDA) and data preprocessing on medical datasets, focusing on heart disease prediction and understanding data visualization techniques.

**Key Concepts Practiced:**

- Exploratory Data Analysis (EDA)
- Data visualization techniques
- Statistical summary and descriptive analysis
- Data cleaning and preprocessing
- Understanding medical datasets
- Pattern recognition in health data

**Datasets Used:**

- Heart Disease Dataset (`Heart.csv`) - Medical data for cardiovascular disease prediction
- Additional heart disease dataset (`Heart.xlsx`) - Extended medical records

**Types of Questions Covered:**

- Loading and examining dataset structure
- Statistical summary of numerical and categorical variables
- Data visualization using various plot types (histograms, scatter plots, box plots)
- Identifying patterns and correlations in medical data
- Data cleaning and handling missing values
- Feature analysis for heart disease prediction

**Skills Developed:**

- Data manipulation using Pandas
- Statistical analysis and interpretation
- Creating effective visualizations with Matplotlib/Seaborn
- Understanding medical data characteristics
- Preprocessing techniques for machine learning

See the folder `Lab - 01 (28th July, 2025)` for the full notebook, datasets, and detailed analysis.

---

## Lab 02: Find-S Algorithm Implementation

**Aim:**
To implement the Find-S algorithm from scratch for concept learning, understanding hypothesis space and the process of finding the most specific hypothesis that fits positive training examples.

**Key Concepts Practiced:**

- Concept learning fundamentals
- Hypothesis space exploration
- Find-S algorithm implementation
- Most specific hypothesis identification
- Machine learning algorithm development from scratch
- Understanding positive and negative examples

**Datasets Used:**

- EnjoySport Dataset (`enjoysport.csv`) - Classic concept learning dataset
- Smily Dataset (`smily.csv`) - Additional dataset for algorithm testing

**Types of Questions Covered:**

- Understanding the concept learning problem
- Implementing Find-S algorithm step by step
- Processing positive and negative training examples
- Hypothesis generalization and specialization
- Algorithm validation and testing
- Interpreting results and limitations

**Skills Developed:**

- Algorithm implementation from theoretical concepts
- Understanding machine learning fundamentals
- Data structure manipulation for hypothesis representation
- Step-by-step algorithm debugging and validation
- Concept learning theory application

See the folder `Lab - 02 (4th August, 2025)` for the complete implementation, datasets, and detailed algorithm explanation.

---

## Lab 03: Candidate Elimination Algorithm

**Aim:**
To implement the Candidate Elimination algorithm for concept learning, exploring version space computation and maintaining both specific and general boundaries of the hypothesis space.

**Key Concepts Practiced:**

- Version space concept and computation
- Candidate Elimination algorithm implementation
- Specific boundary (S) and General boundary (G) management
- Hypothesis space pruning and refinement
- Concept learning with both positive and negative examples
- Algorithm convergence and termination conditions

**Datasets Used:**

- EnjoySport Dataset (`enjoysport.csv`) - Primary dataset for concept learning
- Custom training examples for algorithm validation

**Types of Questions Covered:**

- Understanding version space theory
- Implementing Candidate Elimination step by step
- Managing specific and general boundary sets
- Processing mixed positive and negative examples
- Hypothesis consistency checking
- Algorithm termination and result interpretation

**Skills Developed:**

- Advanced algorithm implementation
- Set operations and boundary management
- Understanding machine learning theory deeply
- Complex data structure manipulation
- Algorithm analysis and optimization

See the folder `Lab - 03 (4th August, 2025)` for the complete implementation, algorithm walkthrough, and theoretical explanations.

---

## Lab 04: Regression Analysis on Real-World Datasets

**Aim:**
To implement and analyze various regression algorithms (linear, multiple, polynomial, ridge) on real-world datasets, interpret results, and visualize findings.

**Key Concepts Practiced:**

- Simple and multiple linear regression
- Model interpretation (coefficients, R², p-values)
- Confidence and prediction intervals
- Residual analysis and regression assumptions
- Data visualization (scatter plots, residual plots)
- Statistical significance testing

**Datasets Used:**

- NBA franchise values and revenues (forbes.com/nba-valuations)
- MLB franchise values and revenues (forbes.com/mlb-valuations/list)
- Oil and gasoline prices (eia.doe.gov)

**Types of Questions Covered:**

- Building regression models to predict franchise values from revenues
- Interpreting regression coefficients in business context
- Making predictions for specific revenue values
- Evaluating model fit using R² and residual plots
- Constructing confidence and prediction intervals
- Testing statistical significance of relationships
- Providing investment advice based on regression results

**Skills Developed:**

- Data preprocessing and visualization
- Applying regression using Python (scikit-learn, statsmodels)
- Interpreting statistical output for real-world decision making
- Communicating findings in both technical and simple terms

See the folder `Lab - 04 (11th August, 2025)` for the full notebook, code, and detailed explanations for each question.
