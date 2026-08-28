# KNN_Implementation
**Project Title: Social Network Ads Classification using K-Nearest Neighbors (K-NN)**

**Description:**
This project demonstrates how to implement a K-Nearest Neighbors (K-NN) classification model to predict whether a user will purchase a product based on demographic features such as Age and Estimated Salary. Using the `Social_Network_Ads.csv` dataset, the notebook walks through data preprocessing, model fitting, performance evaluation, and decision boundary visualization.

**Key Concepts Covered:**

* **Dataset Ingestion & Feature Selection:** Extracting key predictor variables (`Age` and `Estimated Salary`) and target labels (`Purchased`).
* **Train/Test Splitting:** Partitioning data into training (75%) and testing (25%) sets using Scikit-Learn's `train_test_split`.
* **Feature Scaling:** Applying `StandardScaler` to normalize feature ranges, preventing larger scale values from dominating the distance metrics used by K-NN.
* **K-NN Model Training:** Building a `KNeighborsClassifier` using 5 neighbors (`n_neighbors = 5`) and Euclidean distance metric (`metric = 'minkowski'`, `p = 2`).
* **Model Evaluation & Visualization:**
* Evaluating test predictions using a **Confusion Matrix**.
* Visualizing non-linear decision boundaries for both training and test sets using `Matplotlib` contour plots (`plt.contourf`).



**Use Case:**
This notebook provides a clear reference for binary classification tasks where distance-based algorithms are applied, highlighting the necessity of feature scaling and visual interpretation of decision regions.
