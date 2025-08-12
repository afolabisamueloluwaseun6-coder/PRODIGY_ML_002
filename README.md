# 🛒 Customer Segmentation using K-Means Clustering

## 📌 Overview
This project demonstrates **customer segmentation** using the **K-Means clustering algorithm** on mall customer data.  
The dataset contains customer demographic and spending information, which is analyzed to identify distinct customer groups.  
Such segmentation can help businesses target customers more effectively and plan marketing strategies.

---

## 📂 Dataset Information

**Source:** [Kaggle -https://www.canva.com/link?target=https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fvjchoudhary7%2Fcustomer-segmentation-tutorial-in-python&design=DAFpRxy47kU&utl=h61d045f407&accessRole=viewer&linkSource=document]

**Features:**
- `CustomerID` → Unique customer identifier  
- `Gender` → Male/Female  
- `Age` → Age of the customer  
- `Annual Income (k$)` → Annual income in thousand dollars  
- `Spending Score (1-100)` → A score assigned based on purchasing behavior  

---

## 🎯 Problem Statement
You own a shopping mall and want to identify **target customer groups** to:
- Design tailored marketing campaigns  
- Optimize promotional strategies  
- Focus on customers with the highest potential conversion rates  

---

## ⚙️ Requirements

- Python **3.8+**
- Libraries:
  ```bash
  pip install pandas numpy matplotlib scikit-learn


---

## 🚀 Project Workflow

1. **Load Dataset**
   Read `Mall_Customers.csv` into a pandas DataFrame.

2. **Feature Selection**
   Use `Annual Income (k$)` and `Spending Score (1-100)` for clustering.

3. **Feature Scaling**
   Apply `StandardScaler` to normalize features.

4. **Find Optimal Clusters**

   * **Elbow Method** → Minimize inertia
   * **Silhouette Score** → Maximize cluster separation
   * Save plots as `elbow_silhouette.png`

5. **K-Means Clustering**

   * Train K-Means with optimal `K` (default: 5)
   * Assign cluster labels to each customer

6. **Cluster Visualization**

   * Scatter plot colored by cluster labels
   * Save as `customer_segments.png`

7. **Cluster Analysis**

   * Summarize average income, spending score, and age per cluster
   * Identify dominant gender in each cluster

8. **Save Results**

   * Export clustered data to `Mall_Customers_Clustered.csv`

---

## 📊 Outputs

* **`elbow_silhouette.png`** → Optimal cluster selection plots
* **`customer_segments.png`** → Cluster visualization
* **`Mall_Customers_Clustered.csv`** → Dataset with assigned cluster labels

---

## 📤 Example Usage

```bash
python mall_customer_segmentation.py
```

This will:

* Generate the elbow & silhouette plots
* Run K-Means clustering
* Save cluster visualization
* Output clustered dataset

---

## 🎯 Insights from Segmentation

By running this analysis, you can:

* Identify **high-spending high-income** customers
* Detect **low-income low-spending** groups
* Target **young high-spenders** for premium marketing
* Plan discounts for **low-spending high-income** customers

---

## 📄 License

This project is released under the **MIT License** – feel free to use and adapt.

---

## 🙌 Acknowledgements

Dataset from Kaggle course.
This project is for **educational purposes** to demonstrate K-Means clustering in Python.
