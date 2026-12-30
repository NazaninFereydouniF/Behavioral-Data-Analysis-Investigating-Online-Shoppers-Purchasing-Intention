#Behavioral Data Analysis: Investigating Online Shoppers' Purchasing Intention
'''
Project Overview:
This project investigates online shopping session behavior using exploratory data analysis and statical methods.
The primary objective is to examine how browsing activity, visitor characteristics, and interactio patterns are associated with observed purchasing outcomes.

Research Questions:
1- Do browsing patterns differ between purchasing and non-purchasing sessions?
2- Is browsing duration associated with purchasing outcomes?
3- Do new and returning visitors exhibit different purchase rates?
4- Are purchasing outcomes associated with weekend activity?
5- Which behavioral variables exhibit the strongest association with purchasing outcomes?

Dataset:
"Online Shoppers Purchasing Intention Dataset"
Source: UCI Machine Learning Repository

Tools and Libraries:
* NumPy
* Pandas
* Matplotlib
* Seaborn
* SciPy
* Statsmodels

Methodology:
1. Data inspection and quality assessment
2. Data cleaning and pre-processing
3. Behavioral feature engineering
4. Exploratory data analysis
5. Statistical visualization
6. Hypothesis testing
7. Sensitivity analysis
8. Research interpretation
'''

#Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from scipy import stats
from statsmodels.stats.multitest import multipletests

#Visualization Settings
sns.set_theme(style= 'whitegrid', context= 'notebook', palette= 'deep')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.titleweight'] = 'bold'

#Random seed for reproducibility
np.random.seed(97)

#Load Dataset
DATA_PATH = Path('online_shoppers_intention.csv')
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH.resolve()}")
df = pd.read_csv(DATA_PATH)

#Initial Data Inspection
print('Number of Observations: ', df.shape[0])
print('Number of Variables: ', df.shape[1])
df.head()
df.info()
df.dtypes.to_frame(name= 'Data_Type')
df.describe()
df.describe(include= 'object')

unique_values = pd.DataFrame({'Unique_Count': df.nunique(), 'Data_Type': df.dtypes.astype(str)})
print(unique_values.sort_values('Unique_Count', ascending= False))

numeric_data = df.select_dtypes(include= np.number).to_numpy()
print('Array Dimensions: ', numeric_data.ndim)
print('Array Shape: ', numeric_data.shape)
print('Array Type: ', numeric_data.dtype)
print('Number of numerical elements: ', numeric_data.size)

#Data Quality Assessment
missing_summary = pd.DataFrame({'Missing_count': df.isnull().sum(), 'Missing_Percentage': (df.isnull().mean() * 100)})
print(missing_summary.sort_values('Missing_Percentage', ascending= False))

duplicate_count = df.duplicated().sum()
duplicate_percentage = (duplicate_count / len(df)) * 100
print('Duplicate Rows: ', duplicate_count)
print(f"Duplicate Percentage: {duplicate_percentage: .2f} %")

numeric_columns = df.select_dtypes(include= np.number).columns

infinite_summary = pd.Series(np.isinf(df[numeric_columns]).sum(), name= 'Infinite_Count')
print(infinite_summary)

non_negative_columns = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay"]
for column in non_negative_columns:
    invalid_count = (df[column] < 0).sum()
    print(f"{column}: {invalid_count} negative observations.")

for column in ["BounceRates", "ExitRates"]:
    invalid_count = (df[column] < 0) | (df[column] > 1).sum()
    print(f"{column}: {invalid_count} out of range observations.")

target_counts = df["Revenue"].value_counts()
target_percentage = (df["Revenue"].value_counts(normalize= True) * 100)
target_summary = pd.DataFrame({'Count': target_counts, 'Percentage': target_percentage})
print(target_summary)

#Data Cleaning
df_clean = df.copy()
assert df_clean.isnull().sum().sum() == 0, ('Missing values detected.')
assert np.isfinite(df_clean.select_dtypes(include= np.number)).all().all(), 'Infinite values detected.'
assert set(df_clean["Revenue"].unique()).issubset({True, False})

print('Cleaned dataset shape: ', df_clean.shape)

categorical_columns = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]

for column in categorical_columns:
    df_clean[column] = (df_clean[column].astype('category'))
    print('Categorical variables converted.')
    print(df_clean.dtypes)

month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
df_clean['Month'] = pd.Categorical(df_clean['Month'], categories= month_order, ordered= True)

#Feature Engineering
#Total activity:
df_clean['Total_Pages'] = (df_clean['Administrative'] + df_clean['Informational'] + df_clean['ProductRelated'])
#Total interaction:
df_clean['Total_Duration'] = (df_clean['Administrative_Duration'] + df_clean['Informational_Duration'] + df_clean['ProductRelated_Duration'])
#Average time per visited page:
df_clean['Average_Page_Duration'] = np.divide(df_clean['Total_Duration'], df_clean['Total_Pages'], out= np.full(len(df_clean), np.nan), where= df_clean['Total_Pages'].to_numpy() > 0)
#Product browsing share:
df_clean['Product_Page_Share'] = np.divide(df_clean['ProductRelated'], df_clean['Total_Pages'], out= np.full(len(df_clean), np.nan), where= df_clean['Total_Pages'].to_numpy() > 0)
#Product duraing share:
df_clean['Product_Duration_Share'] = np.divide(df_clean['ProductRelated_Duration'], df_clean['Total_Duration'], out= np.full(len(df_clean), np.nan), where= df_clean['Total_Duration'].to_numpy() > 0)
#Purchase outcome as a numerical variable:
df_clean['Purchase_Flag'] = (df_clean['Revenue'].astype(int))

print(df_clean[["Total_Pages", "Total_Duration", "Average_Page_Duration", "Product_Page_Share", "Product_Duration_Share", "Purchase_Flag"]].head())

#New features:
new_features = ["Total_Pages", "Total_Duration", "Average_Page_Duration", "Product_Page_Share", "Product_Duration_Share"]

print(df_clean[new_features].describe().T)

#Data Statistics
behavioral_features = ["Administrative", "Informational", "ProductRelated", "Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "Total_Pages", "Total_Duration", "Average_Page_Duration", "Product_Page_Share", "Product_Duration_Share", "BounceRates", "ExitRates", "PageValues"]
group_summary = (df_clean.groupby('Revenue', observed= False)[behavioral_features].agg(['mean', 'median', 'std', 'min', 'max']))
print(group_summary)

#Comparing purchasing rates in different groups
visitor_analysis = (df_clean.groupby('VisitorType', observed= False)['Purchase_Flag'].agg(Total_Sessions= 'count', Total_Purchases= 'sum', Purchase_Rate= 'mean'))
visitor_analysis['Purchase_Rate'] *= 100
print(visitor_analysis)

#Monthly analysis
month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_analysis = (df_clean.groupby('Month', observed= False)['Purchase_Flag'].agg(Sessions= 'count', Purchases= 'sum', Purchase_Rate= 'mean'))
monthly_analysis['Purchase_Rate'] *= 100
monthly_analysis = monthly_analysis.reindex(month_order)
print(monthly_analysis)

#Univariate Analysis
distribution_features = ["Administrative", "Informational", "ProductRelated", "ProductRelated_Duration", "Total_Pages", "Total_Duration", "BounceRates", "ExitRates", "PageValues"]

fig, axes = plt.subplots(3, 3, figsize= (16, 12))
for ax, column in zip(axes.flatten(), distribution_features):
    sns.histplot(data= df_clean, x= column, kde= True, ax= ax)
    ax.set_title(f"Distribution of {column}")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 3, figsize= (16, 9))
box_features = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "Total_Duration", "PageValues", "Total_Pages"]
for ax, column in zip(axes.flatten(), box_features):
    sns.boxplot(x= df_clean[column], ax= ax)
    ax.set_title(f"Boxplot: {column}")
plt.tight_layout()
plt.show()

#Skewness
skewness_results = (df_clean[distribution_features].skew().sort_values(ascending= False))
print(skewness_results.to_frame(name= 'Skewness'))

plt.figure(figsize= (10, 5))
sns.barplot(x= skewness_results.values, y= skewness_results.index)

plt.axvline(0, color= 'black', linewidth= 1)
plt.title('Skewness of Behavioral Variables')
plt.xlabel('Skewness')
plt.ylabel('Variable')
plt.tight_layout()
plt.show()

#Bivariate Analysis
plt.figure(figsize= (10, 6))
sns.kdeplot(data= df_clean, x= 'ProductRelated_Duration', hue= 'Revenue', fill= True, common_norm= False, alpha= 0.3)
plt.title('Product Browsing Duration by Purchase Outcome')
plt.xlabel('Product Browsing Duration')
plt.ylabel('Density')
plt.tight_layout()
plt.show()

plt.figure(figsize= (9, 6))
sns.violinplot(data= df_clean, x= 'Revenue', y= 'Total_Pages', hue= 'Revenue', inner= 'quart', cut= 0)
plt.title('Total Pages Visited by Purchase Outcome')
plt.xlabel('Purchase Outcome')
plt.ylabel('Total Pages')
plt.tight_layout()
plt.show()

plt.figure(figsize= (10, 6))
sns.scatterplot(data= df_clean, x= 'Total_Pages', y= 'Total_Duration', hue= 'Revenue', alpha= 0.45)
plt.title('Relationship Between Browsing Activity and Duration')
plt.xlabel('Total Pages')
plt.ylabel('Total Duration')
plt.tight_layout()
plt.show()

plot_data = df_clean[(df_clean['Total_Pages'] > 0) & (df_clean['Total_Duration'] >= 0)].copy()
plt.figure(figsize= (10, 6))
sns.scatterplot(data= plot_data, x= 'Total_Pages', y= 'Total_Duration', hue= 'Revenue', alpha= 0.35)
plt.yscale('symlog')
plt.title('Browsing Activity: Log-like Scale')
plt.tight_layout()
plt.show()

#Categorical Analysis
#1
plt.figure(figsize= (9, 5))
sns.countplot(data= df_clean, x= 'VisitorType', hue= 'Revenue')
plt.title('Visitor Type by Purchase Outcome')
plt.xlabel('Visitor Type')
plt.ylabel('Number of Sessions')
plt.tight_layout()
plt.show()

#2
visitor_rates = (df_clean.groupby('VisitorType', observed= True)['Purchase_Flag'].mean().mul(100).reset_index(name= 'Purchase_Rate'))

plt.figure(figsize= (9, 5))
ax = sns.barplot(data= visitor_rates, x= 'VisitorType', y= 'Purchase_Rate')

for container in ax.containers:
    ax.bar_label(container, fmt= '%.1f%%', padding= 3)

plt.title('Purchase Rate by Visitor Type')
plt.xlabel('Visitor Type')
plt.ylabel('Purchase Rate (%)')
plt.tight_layout()
plt.show()

#3
weekend_rates  = (df_clean.groupby('Weekend', observed= False)['Purchase_Flag'].mean().mul(100).reset_index())
weekend_rates['Weekend'] = (weekend_rates['Weekend'].map({True: 'Weekend', False: 'Weekday'}))

plt.figure(figsize= (9, 5))
sns.barplot(data= weekend_rates, x= 'Weekend', y=' Purchase_Flag')
plt.title('Purchase Rate: Weekday vs Weekend')
plt.xlabel('Day Type')
plt.ylabel('Purchase Rate (%)')
plt.tight_layout()
plt.show()

#4
monthly_plot = monthly_analysis.reset_index()
plt.figure(figsize= (11, 5))
sns.lineplot(data= monthly_plot, x= 'Month', y= 'Purchase_Rate', markers= 'o')
plt.title('Monthly Purchasing Intention')
plt.xlabel('Month')
plt.ylabel('Purchase Rate (%)')
plt.xticks(rotation= 45)
plt.tight_layout()
plt.show()

#Correlation Analysis
correlation_features = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Total_Pages", "Total_Duration", "Average_Page_Duration", "Product_Page_Share", "Product_Duration_Share", "Purchase_Flag"]
correlation_matrix = (df_clean[correlation_features].corr(method= 'pearson'))

plt.figure(figsize= (15, 11))
sns.heatmap(correlation_matrix, annot= True, cmap= 'coolwarm', center= 0, fmt= '.2f', linewidths= 0.5)
plt.title('Pearson Correlation Matrix')
plt.tight_layout()
plt.show()

pearson_corr = df_clean[correlation_features].corr(method= 'pearson')
spearman_corr = df_clean[correlation_features].corr(method= 'spearman')

fig, axes = plt.subplots(1, 2, figsize= (20, 8))
sns.heatmap(pearson_corr, cmap= 'coolwarm', center= 0, ax= axes[0])
axes[0].set_title('Pearson Correlation')
sns.heatmap(spearman_corr, cmap= 'coolwarm', center= 0, ax= axes[1])
axes[1].set_title('Spearman Correlation')
plt.tight_layout()
plt.show()

#Outlier Analysis
outlier_features = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration", "Total_Duration", "PageValues", "Total_Pages"]

outlier_results = []

for column in outlier_features:
    Q1 = df_clean[column].quantile(0.25)
    Q3 = df_clean[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df_clean[(df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)]
    outlier_results.append({'Variable': column, 'Q1': Q1, 'Q3': Q3, 'IQR': IQR, 'Lower_Bound': lower_bound, 'Upper_Bound': upper_bound, 'Outlier_Count': len(outliers), 'Outlier_Percentage': (len(outliers) / len(df_clean)) * 100})

outlier_table = pd.DataFrame(outlier_results)
print(outlier_table)

fig, axes = plt.subplots(2, 3, figsize= (16, 9))

for ax, column in zip(axes.flatten(), outlier_features):
    sns.boxplot(x= df_clean[column], ax= ax)
    ax.set_title(f"Outlier Analysis: {column}")

plt.tight_layout()
plt.show()

#Hypothesis Testing
#difference between the time of visiting the products for buyers & non-buyers
buyers = df_clean.loc[df_clean['Revenue'] == True, 'ProductRelated_Duration'].dropna()
non_buyers = df_clean.loc[df_clean['Revenue'] == False, 'ProductRelated_Duration'].dropna()
U_statistic, p_value = stats.mannwhitneyu(buyers, non_buyers, alternative= 'two-sided')
print('Mann-Whitney U Test')
print('U statistic: ', U_statistic)
print('P-value: ', p_value)

if p_value < 0.05:
    print('Statistically significant difference.')
else:
    print('No statistically significant difference.')

n1 = len(buyers)
n2 = len(non_buyers)
rank_biserial = (1 - (2 * U_statistic) / (n1 * n2))
print('Rank-Biserial Correlation: ', rank_biserial)

#difference between number of visited pages
buyers_pages = df_clean.loc[df_clean['Revenue'] == True, 'Total_Pages']
non_buyers_pages = df_clean.loc[df_clean['Revenue'] == False, 'Total_Pages']
U_stat, p_val = stats.mannwhitneyu(buyers_pages, non_buyers_pages, alternative= 'two-sided')
print('U statistic: ', U_stat)
print('P-value: ', p_val)

#relation between type of user with purchase
contingency_table = pd.crosstab(df_clean['VisitorType'], df_clean['Revenue'])
chi2, p_value, dof, expected = (stats.chi2_contingency(contingency_table))
print('Contingency Table: ', contingency_table)
print('Chi-square statistic: ', chi2)
print('Degrees of freedom: ', dof)
print('P-value: ', p_value)
print('/nExpected frequencies: ')
print(pd.DataFrame(expected, index= contingency_table.index, columns= contingency_table.columns))

n = contingency_table.to_numpy().sum()
rows, columns = contingency_table.shape
cramers_v = np.sqrt(chi2 / (n * min(rows -1, columns -1)))
print("Cramer's V: ", cramers_v)

#relation between weekend by purchase
weekend_table = pd.crosstab(df_clean['Weekend'], df_clean['Revenue'])
chi2_weekend, p_weekend, dof, expected = (stats.chi2_contingency(weekend_table))
print('Weekend vs Purchase', weekend_table)
print('Chi-square: ', chi2_weekend)
print('P-value: ', p_weekend)

#Benjamini–Hochberg method
test_names = ["Product duration", "Total pages", "Visitor type", "Weekend"]
p_values = [p_value if False else np.nan, np.nan, np.nan, np.nan]

_, p_product_duration = stats.mannwhitneyu(buyers, non_buyers, alternative= 'two-sided')
_, p_total_pages = stats.mannwhitneyu(buyers_pages, non_buyers_pages, alternative= 'two-sided')
_, p_visitor_type, _, _ = stats.chi2_contingency(contingency_table)
_, p_weekend, _, _ = stats.chi2_contingency(weekend_table)

test_results = pd.DataFrame({'Hypothesis': test_names, 'P_Value': [p_product_duration, p_total_pages, p_visitor_type, p_weekend]})

reject, adjusted_p, _, _ = multipletests(test_results['P_Value'], alpha= 0.05, method= 'fdr_bh')

test_results['Adjusted_P_Value'] = adjusted_p
test_results['Significant_After_Correction'] = reject

print(test_results)

#Research Findings
#compare mean & median for users' behavior
final_comparison = (df_clean.groupby('Revenue', observed= False)[["Total_Pages", "Total_Duration", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues"]].agg(['mean', 'median']))
print(final_comparison)

#comparison of purchase rate
comparison_data = (df_clean.groupby('VisitorType', observed= False)['Purchase_Flag'].mean().mul(100).reset_index())

plt.figure(figsize= (9, 5))
ax = sns.barplot(data= comparison_data, x= 'VisitorType', y= 'Purchase_Flag')

for container in ax.containers:
    ax.bar_label(container, fmt= "%.1f%%", padding= 3)

plt.title('Purchase Conversion Rate by Visitor Type')
plt.xlabel('Visitor Type')
plt.ylabel('Conversion Rate (%)')
plt.tight_layout()
plt.show()

#purchase counts vs. non-purchase counts
purchase_counts = df_clean['Revenue'].value_counts()

plt.figure(figsize= (7, 7))
plt.pie(purchase_counts, labels= ['Non-Purchase', 'Purchase'], autopct= "%1.1f%%", startangle= 90)
plt.title('Distribution of Purchase Outcomes')
plt.tight_layout()
plt.show()

#total purchase rate
total_sessions = len(df_clean)
total_purchases = df_clean['Purchase_Flag'].sum()
conversion_rate = (total_purchases / total_sessions) * 100
print('Total sessions: ', total_sessions)
print('Total purchases: ', total_purchases)
print(f"Overall conversion rate: {conversion_rate: .2f}%")

#Data Summary
report = {'Total Sessions': len(df_clean), 'Total Purchases': int(df_clean['Purchase_Flag'].sum()), 'Conversion Rate (%)': conversion_rate, 'Unique Visitor Types': (df_clean['VisitorType'].nunique()), 'Average Total Pages': (df_clean['Total_Pages'].mean()), 'Average Total Duration': (df_clean['Total_Duration'].mean()), 'Missing Values': (df_clean.isnull().sum().sum()), 'Duplicate Rows After Cleaning': (df_clean.duplicated().sum())}
report_df = pd.DataFrame(report.items(), columns= ['Metric', 'Value'])
print(report_df)

#Export Results
output_dir = Path('results')
figures_dir = output_dir / 'figures'
tables_dir = output_dir / 'tables'

figures_dir.mkdir(parents= True, exist_ok= True)
tables_dir.mkdir(parents= True, exist_ok= True)

df_clean.to_csv(output_dir / "processed_dataset.csv", index= False)
group_summary.to_csv(tables_dir / "purchase_group_summary.csv")
correlation_matrix.to_csv(tables_dir / "correlation_matrix.csv")
outlier_table.to_csv(tables_dir / "outlier_analysis.csv", index= False)
test_results.to_csv(tables_dir / "hypothesis_tests.csv", index= False)
report_df.to_csv(tables_dir / "final_summary.csv", index= False)

print('Project results exported successfully.')

#save
plt.savefig(figures_dir / "purchase_conversion.png", dpi= 300, bbox_inches= 'tight')
