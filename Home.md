Welcome to the surprise_me wiki!
# Load required libraries

import pandas as pd
import numpy as np
from numpy import array
import os
import time
import operator 

from collections import Counter
from dateutil.parser import parse
from itertools import compress, chain
from functools import reduce

import xgboost as xgb
from xgboost import XGBClassifier

from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import auc, accuracy_score

import matplotlib.pyplot as plt
%matplotlib inline

Notes
''' Pending - Target other than binary Pending - Give option to change min_count Pending - Give option to change min_value Pending - Give option to change percentage (current default - 1.32, test and change that value) Done - Code for top percentage - like top 2% generate this much revenue Done - Code for numeric data apart from anomalies Done - Reduce no of insights - Garbage Done - Verbose for num vs num Done - Verbose for cat vs num Pending - Drilldown for other type of variables Pending - Which code to execute (club all function calls) Pending - Take value from front-end and exclude that column from factor_cols list for drilldown R & D - Age vs HeartRisk of Candidate Assignment. As age increases, HeartRisk increases. - Which age group are purchasing more '''
Import packages
# Load required libraries

import pandas as pd
import numpy as np
from numpy import array
import os
import time
import operator 

from collections import Counter
from dateutil.parser import parse
from itertools import compress, chain
from functools import reduce

import xgboost as xgb
from xgboost import XGBClassifier

from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import auc, accuracy_score

import matplotlib.pyplot as plt
%matplotlib inline
Load Data
# Set working directory

path = 'C:\\Users\\10642270\\EDA_Python' # Path where data resides
os.chdir(path) # Change the path to the location of the file
del [path,os] # Clear path variable
# Read the data

file_name = 'REPONSE_TRAINx.txt' # Input file name
data = pd.read_csv(filepath_or_buffer= file_name, sep="|", nrows= 10000) # Load the data into the working environment
del file_name # Clear file_name variable 
type(data)
data.to_csv('test_cbdt_10000_rows.csv')
Target variable
# Give your target variable

target = ["flag_responded_2"] # Input target variable
Data Filteration
Columns removed by user
# Variables that should not be used 

cols_to_remove = ["woe_BUSINESS_CLASS", "woe_PCCIT_DESC", "woe_PAN_GENDER", "woe_STATE", "woe_TAXPAYER_TYPE_2", 
                  "woe_STATUS", "woe_ITR_CODE1", "woe_NON_PAN_CLASS_PRIORITY", "woe_PIN_CODE_CATEGORY", 
                  "woe_AO_NO", "woe_AO_TYPE"] # Input list of columns to be excluded   

data = data.drop(cols_to_remove,axis= 1) # Drop the columns from the data frame
del cols_to_remove # Clear cols_to_remove variable
Constant Columns
# Remove constant columns from dataframe

#data_new = data.loc[:, data.apply(pd.Series.nunique) == 1]
#const_cols = data_new.columns

data_new = data.loc[:,data.apply(pd.Series.nunique) != 1] # Remove constant columns and original data set
const_cols = list(set(data.columns)-set(data_new.columns)) # List of constant columns removed from the dataset
const_cols
Zero Variance Columns
# Function to identify near zero variance columns i.e, columns with variance less than 1%

def near_zero_var(x):
    
    # If the column is categorical, do label encoding and convert to integer
    if x.dtype == "object":
        x = x.dropna()
        x = x.astype(str)
        x = LabelEncoder().fit_transform(x)
    
    # Calculate variance and return True if the variance is less than 5% else return false
    if np.var(x) < 0.01:
        return(True)
    else:
        return(False)
    
index_list = list(map(near_zero_var,[data_new[i] for i in data_new.columns])) # store the value returned by function in a list
zero_var_cols = list(data_new.columns[index_list]) # Identify columns with near zero variance

del index_list
zero_var_cols
High Missing Values
# Columns with more than n% missing values

k = 0.5 # Specify threshold

null_percent = data.isnull().sum() / len(data) # Identify percentage of missing values in each column
high_missing_cols = null_percent[null_percent > k].index # list of columns with more missing values than the threshold

del null_percent
high_missing_cols
# Identify columns to be removed
cols_to_remove = list(high_missing_cols) + zero_var_cols + const_cols # All columns to be removed
cols_not_to_remove = [] # Input columns which should not be removed

cols_to_remove = list(set(cols_to_remove) - set(cols_not_to_remove) - set(target)) # Remove only these columns from dataframe

del cols_not_to_remove, const_cols, zero_var_cols, high_missing_cols
# Create a new data frame by removing all unimportant columns
data_new = data.drop(cols_to_remove, axis=1) # Remove all the unnecessary columns

del cols_to_remove
Column Identification
Dates
# Function to identify if a date is stored as string
def is_date(series):
    try: 
        series = series.dropna() # Remove nulls from the series
        series = series[:1001] # Check only for the first 1000 rows
        #all(series.apply(lambda x: parse(x))) 
        all([parse(x) for x in series]) # Parse returns true if the object is date. If all rows are date, return true
        return True
    
    except Exception: # Return false if there is an exception
        
        return False
# Dates stored in ddmmyyyy format. Should include other formats later
# Dates stored in yyyymmdd and ddmmyyyy formats are already handled in the above function.
def is_date_in_numeric(series):
    series = series.dropna() # Remove nulls from the series
    series = series[:1001] # Check only for the first 1000 rows
    
    try:
        
        if not(all([len(str(x)) == 8 for x in series])): # Length must be exactly 8 characters
            return False
    
        if not(all([float(str(x)[-4:]) > 1850 and float(str(x)[:4]) < 2050 for x in series])): # Year should be between 1850 and 2050
            return False
       
        if not(all([float(str(x)[2:4]) < 13 for x in series])): # Month cannot be more than 12
            return False
    
        if not(all([float(str(x)[0:2]) < 32 for x in series])): # Date cannot be more than 12
            return False
    
    except ValueError:
        return False
    
    return True 
x = list(data_new.apply(lambda x: is_date(x))) # Get the index of all date columns
y = list(data_new.apply(lambda x: is_date_in_numeric(x))) # Get the index of all date columns
date_cols = list(set(list(data_new.columns[list(compress(range(len(y)), y))]) + \
            list(data_new.columns[list(compress(range(len(x)), x))]))) # Extract all date columns and store in date_cols variable

del x,y
date_cols
Factors
# Function that identifies columns with less than 20 categories
def cat_cols_identifier(series):
    series = series.dropna() # Remove all null values
    
    s = pd.Series(series, dtype="category") # Convert the series into category for checking number of levels
    
    if s.nunique() < 20: # Return false if levels are more than 20 of the data 
        return True
Numerics
# Identify numeric and factor cols
numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']

numeric_cols = list(data_new.select_dtypes(include=numerics).columns) # All numeric cols
factor_cols = list(data_new.select_dtypes(include=['object']).columns) # All object dtype cols

# Identify factor columns stored as numeric
x = list(data_new[numeric_cols].apply(lambda x: cat_cols_identifier(x))) # Get the index of all ID columns
low_level_cols = list(set(list(data[numeric_cols].columns[list(compress(range(len(x)), x))]))) # Extract all low level columns

# Exclude low levels cols from numeric cols and add to factor cols
factor_cols = factor_cols + low_level_cols # Group low level columns and factor cols
numeric_cols = list(set(numeric_cols) - set(low_level_cols)) # Remove low levels columns from numeric columns

# Exclude date columns from numeric and factor columns
numeric_cols = list(set(numeric_cols) - set(date_cols)) # Remove date columns from numeric columns
factor_cols = list(set(factor_cols) - set(date_cols)) # Remove date columns from factor columns

del x, low_level_cols 
IDs
# Function to check if the column is an ID column
def is_id(x):
    
    s = pd.Series(x, dtype="category") # Convert the series into category for checking number of levels
    if not(s.nunique() > 0.25*len(x)): # IDs usually have more nlevels. Return false if levels are less than 25% of the data 
        return False
    
    try:
        if min(x) <= 0: # ID columns does not have negative or zero values
            return False
        
        if not(all([float(y).is_integer() for y in x])): # ID columns does not have decimal values
            return False
    
    except TypeError:
        return True
    
    return True
x = list(data[factor_cols + numeric_cols].apply(lambda x: is_id(x))) # Get the index of all ID columns
ID_cols = list(set(list(data[factor_cols + numeric_cols].columns[list(compress(range(len(x)), x))]))) # Extract all ID columns and store in ID_cols variable

del x
ID_cols
# Exclude ID columns from numeric and factor columns
numeric_cols = list(set(numeric_cols) - set(ID_cols)) # Remove date columns from numeric columns
factor_cols = list(set(factor_cols) - set(ID_cols)) # Remove date columns from factor columns
print("Factor_Cols: " + str(factor_cols))
print("\nNumeric_Cols: " + str(numeric_cols))
print("\nID_Cols: " + str(ID_cols))
print("\nDate_Cols: " + str(date_cols))
print("\nTarget variable:\n" + str(target))
# Change if the data type is not identified correctly
factor_cols_new = ['AO_NO']
numeric_cols_new = []
ID_cols_new = []
date_cols_new = []

# Modify the list
factor_cols = list(set(factor_cols) - set(ID_cols_new) - set(date_cols_new) - set(numeric_cols_new) - set(target)) + factor_cols_new
numeric_cols = list(set(numeric_cols) - set(ID_cols_new) - set(date_cols_new) - set(factor_cols_new) - set(target)) + numeric_cols_new
ID_cols = list(set(ID_cols) - set(numeric_cols_new) - set(date_cols_new) - set(factor_cols_new) - set(target)) + ID_cols_new 
date_cols = list(set(date_cols) - set(ID_cols_new) - set(numeric_cols_new) - set(factor_cols_new) - set(target)) + date_cols_new


del numeric_cols_new, factor_cols_new, ID_cols_new, date_cols_new
Insights in verbose
# Function that converts numeric values to string
def to_str(var):
    return str(list(np.reshape(np.asarray(var), (1, np.size(var)))[0]))[1:-1]

# Function that returns list of numerics as string after converting numeric to its absolute value
def num_to_str(series):
    return list(series.apply(lambda x : str(abs(x))))

# Function that joins (adds) levels of a column based on group by columns
def groupby_helper(x):
    try:
        return pd.Series(dict( 
                        Cat_Level = ("%s" % ', '.join(x['Cat_Level'])),
                        Percentage = ("%s" % '%, '.join(num_to_str(x['Percentage'])))))

    except Exception:
        return pd.Series(dict( 
                        Cat_Level = ("%s" % ', '.join(num_to_str(x['Cat_Level']))),
                        Percentage = ("%s" % '%, '.join(num_to_str(x['Percentage'])))))

# Function that converts report in list format to verbose report in dataframe format
def insight_verbose_ratio(report):
    
    # Converting report in verbose format and compressing for brevity
    insight = list() # Create empty list for storing insight for one category
    text = list(list()) # Create list of list for all category insights
    
    i=0 # Initialize variables. This traverse through all rows of report
    m = 0 # Initialize variable. This checks if all row have been traversed
    while i < len(report): # Loop till end of report
        m = i # Initialize m to i
        string = list() # Create an empty list for storing levels of same category
        
        for j in range(i,len(report)): # Traverse through report for capturing same levels 
            # Check if the levels are same for each non-target variable across target variable
            if (report[i][0] == report[j][0] and report[i][1] == report[j][1] and report[i][2] == report[j][2]):
                string.append(report[j][3]) # Add levels to a list
            else:
                i = j # If levels are not equat, then re-initialize so that same row is not traversed again
                break # Get out of loop, if levels are not equal
        
        text.append(string) # Add all categories
        if i == m: # If no row is left to traverse, get out of loop
            break   
        
    # Converting list to df and back to list for identifying unique levels across both the categories     
    df = pd.DataFrame(report) # Convert list to dataframe
    df = df.iloc[:,0:3] # Select only levels of target variable and both target and non-target category columns
    df = df.drop_duplicates() # Drop duplicates
    df = df.values.tolist() # Convert dataframe back to list
    
    
    # Converting report to verbose format
    insights = list() # Create an empty list
    
    for i in range(len(text)): # Loop till the end of text generated above and convert the text in verbose format
        try:
            insight = str("For " + str(df[i][2]) + ", '" +  ', '.join(text[i]) + "' has higher chance of having value " 
                      + str(df[i][1])  + " for " + str(df[i][0]))  
        except TypeError:
            insight = str("For " + str(df[i][2]) + ", " +  to_str(text[i]) + " has higher chance of having value " 
                      + str(df[i][1])  + " for " + str(df[i][0]))
        insights.append(insight)    
                          
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    return(insights)

# Function that converts report in list format to verbose report in dataframe format
def SpotIQ_insight_verbose(report):

    # Converting report in verbose format and compressing for brevity
    insight = list() # Create empty list for storing insight for one category
    text = list(list()) # Create list of list for all category insights
    percentage = list(list()) # Create list of list for all category level equivalent percentage
    
    i=0 # Initialize variables. This traverse through all rows of report
    m = 0 # Initialize variable. This checks if all row have been traversed
    while i < len(report): # Loop till end of report
        m = i # Initialize m to i
        string = list() # Create an empty list for storing levels of same category
        per = list() # Create an empty list for storing percentage value of same category
        
        for j in range(i,len(report)): # Traverse through report for capturing same levels 
            # Check if the levels are same for each non-target variable across target variable
            if (report[i][0] == report[j][0] and report[i][1] == report[j][1] and report[i][2] == report[j][2]):
                string.append(report[j][3]) # Add levels to a list
                per.append(report[j][4]) # Add percentage to a list
            else:
                i = j # If levels are not equat, then re-initialize so that same row is not traversed again
                break # Get out of loop, if levels are not equal
        
        percentage.append(per) # Add all percentages
        text.append(string) # Add all categories
        if i == m: # If no row is left to traverse, get out of loop
            break   
        
    # Converting list to df and back to list for identifying unique levels across both the categories     
    df = pd.DataFrame(report) # Convert list to dataframe
    df = df.iloc[:,0:3] # Select only levels of target variable and both target and non-target category columns
    df = df.drop_duplicates() # Drop duplicates
    df = df.values.tolist() # Convert dataframe back to list
    
    
    # Converting report to verbose format
    insights = list() # Create an empty list
    
    for i in range(len(text)): # Loop till the end of text generated above and convert the text in verbose format
        try:
            insight = str("For " + str(df[i][2]) + ", '" +  ', '.join(text[i]) + "' comprises " +  ', '.join(percentage[i]) +
                      "% respectively of all values for "+ str(df[i][0])  + " - " + str(df[i][1]))  
        except TypeError:
            insight = str("For " + str(df[i][2]) + ", " +  to_str(text[i]) + " comprises " +  to_str(percentage[i]) +
                      "% respectively of all values for "+ str(df[i][0])  + " - " + str(df[i][1]))  
        insights.append(insight)     
                          
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    
    return(insights)

def insight_verbose_cat_vs_num_top_percent(report):

    insights = list()
    for i in range(len(report)):
        try:
            insight = str(str(report[i][4]) + "% of " + str(report[i][0]) + " is from " + ', '.join(report[i][3]) + 
                          " of " + str(report[i][2]))
        except TypeError:
            insight = str(str(report[i][4]) + "% of " + str(report[i][0]) + " is from " + to_str(report[i][3]) + 
                          " of " + str(report[i][2]))
        insights.append(insight)              
    
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    
    return(insights)

def insight_verbose_num_vs_num(report):

    insights = list()
    for i in range(len(report)):
        if(float(report[i][4]) > 0.8):
            corr = 'strong postive correlation'
        elif(float(report[i][4]) > 0.6):
            corr = 'postive correlation'
        elif(float(report[i][4]) < -0.8):
            corr = 'strong negative correlation'
        elif(float(report[i][4]) < -0.6):
            corr = 'negative correlation'
        
        insight = str(str(report[i][0]) + " and " + str(report[i][2]) + " have " + str(corr) + 
                      " with a correlation coefficient of " + to_str(report[i][4]))
        insights.append(insight)              
    
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    return insights


def insight_verbose_cat_vs_num(report):
    headers = ['Num_Col','level','Cat_Col','Cat_Level','Percentage','Weight']
    df = pd.DataFrame(report, columns= headers)

    df['Percentage'] = pd.to_numeric(df['Percentage'])
    df['String_Verbose'] = np.where(df['Percentage']>=0, '% more', '% less')

    df = df.groupby(['Num_Col','Cat_Col','String_Verbose'])['Num_Col','Cat_Col','String_Verbose','Cat_Level','Percentage']\
        .apply(groupby_helper).reset_index()
        
    insights = list()
    for i in range(len(df)):
        insight = str(df.iloc[i]['Num_Col'] + " for '" + df.iloc[i]['Cat_Level'] + "' " + \
                 df.iloc[i]['Cat_Col'] + " is " + str(df.iloc[i]['Percentage']) + \
                 df.iloc[i]['String_Verbose'] + " as compared to overall " + df.iloc[i]['Num_Col'])
        insights.append(insight)
    
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    return insights
    
def insight_verbose_cat_vs_2_num(report, num_1, num_2):
    headers = ['Num_Col','level','Cat_Col','Cat_Level','Percentage','Weight']
    df = pd.DataFrame(report, columns= headers)

    df['Percentage'] = pd.to_numeric(df['Percentage'])
    df['String_Verbose'] = np.where(df['Percentage']>=0, '% more', '% less')

    df = df.groupby(['Num_Col','Cat_Col','String_Verbose'])['Num_Col','Cat_Col','String_Verbose','Cat_Level','Percentage']\
        .apply(groupby_helper).reset_index()
        
    insights = list()
    for i in range(len(df)):
        if (df.iloc[i]['String_Verbose'] == '% more') :
            insight = str(str(num_1) + " is high and " + str(num_2) + " is low for '"  \
                       + df.iloc[i]['Cat_Level'] + "' " + \
                 df.iloc[i]['Cat_Col'] + " as compared to overall " + str(num_1) + ", " + str(num_2) + " ratio")
            insights.append(insight)
        elif(df.iloc[i]['String_Verbose'] == '% less') :
            insight = str(str(num_1) + " is low and " + str(num_2) + " is high for '"  \
                       + df.iloc[i]['Cat_Level'] + "' " + \
                 df.iloc[i]['Cat_Col'] + " as compared to overall " + str(num_1) + ", " + str(num_2) + " ratio")
            insights.append(insight)
    
    insights = pd.DataFrame(insights) # Convert the list ot dataframe
    return insights        
Insight Generation - Functions
Binary Target vs All Categorical
# Function to generate insights between 2-level categorical target variable vs all other categorical variables

def cat_target_vs_cat(series_1,series_2):
    
    try:
        data[factor_cols[0]] = data[factor_cols[0]].astype(str)
        
        crosstab_df_target = pd.crosstab(data[target].iloc[:,0],data[factor_cols[0]].fillna('missing'), dropna = False).as_matrix()
        row_sum_target = np.sum(crosstab_df_target, axis=1, dtype=None, out=None, keepdims= True)
        ratio_target = row_sum_target/sum(row_sum_target) # Calculate ratio of target variable w.r.t to row sums

    
        crosstab_df = pd.crosstab(series_1,series_2) # Generate a cross tab of target vs categorical variable
        crosstab_mat = crosstab_df.as_matrix() # Convert the crosstab df into matrix for faster computations
        row_sum = np.sum(crosstab_mat, axis=1, dtype=None, out=None, keepdims= True) # Calculate row-wise sum 
    
        col_sum = np.sum(crosstab_mat, axis=0, dtype=None, out=None) # Calculate column-wise sum
        '''
        Every level must have minimum number of observations to generate insight. Otherwise it is difficult
        to say whether the data spread is more of a chance or actual representation. 
    
        Min obeservations criteria is set depending on the number of levels. If the number of levels is more, 
        then min-value per level is less and viceversa
        '''
        min_count = max(data_new.shape[0] * 0.4 / len(crosstab_df.columns), 0.02 * data_new.shape[0]) # Calculate min value
        col_sum = np.where(col_sum > min_count, col_sum, float("Inf")) # Consider only those levels which has min no of observations
        ratio_feature = crosstab_mat/col_sum # Convert the observations into ratio w.r.t to column sums
    
        temp = ratio_feature > 1.32*ratio_target # Identify those value which deviate away from normal 
    
        indices = np.where(temp == True) # Identify the index of those values for report generation
    
        report = list(list()) # Create an empty list of list
        for i in range(len(indices[0])):
            j = indices[0][i] # Store row value
            k = indices[1][i] # Store column value
            report_1 = [''.join(target),crosstab_df.index[j], 
                        "insert_col_name",crosstab_df.columns[k], 
                        format(((ratio_feature[j,k] - ratio_target[j]) * 100 / ratio_target[j])[0],'.2f') , 
                        0.8] # Create a list for each insight
            report.append(report_1) # Store all insights in a single list

        return report # Return the report stored as an insight
    
    except Exception:
        return ''
      
All Categorical vs All Categorical
# Function to generate insights between categorical variable vs all other categorical variables

def cat_vs_cat(series_1,series_2):
    
    crosstab_df = pd.crosstab(series_1,series_2) # Generate a cross tab of categorical vs categorical variable
  
    crosstab_mat = crosstab_df.as_matrix() # Convert the crosstab df into matrix for faster computations
    
    row_sum = np.sum(crosstab_mat, axis=1, dtype=None, out=None, keepdims= True) # Calculate row-wise sum
    ratio_target = row_sum/len(series_1) # Calculate ratio of target variable w.r.t to row sums
    
    col_sum = np.sum(crosstab_mat, axis=0, dtype=None, out=None) # Calculate column-wise sum
    '''
    Every level must have minimum number of observations to generate insight. Otherwise it is difficult
    to say whether the data spread is more of a chance or actual representation. 
    
    Min obeservations criteria is set depending on the number of levels. If the number of levels is more, 
    then min-value per level is less and viceversa
    '''
    min_count = max(data_new.shape[0] * 0.4 / len(crosstab_df.columns), 0.02 * data_new.shape[0]) # Calculate min value for level
    min_value = 20

    crosstab_mat = np.where(row_sum > min_count,crosstab_mat,0)
    crosstab_mat = np.where(crosstab_mat > min_value,crosstab_mat,0)
   
    col_sum = np.where(col_sum > min_count, col_sum, float("Inf")) # Consider only those levels which has min no of observations
    ratio_feature = crosstab_mat/col_sum # Convert the observations into ratio w.r.t to column sums
    
    temp = ratio_feature > 1.32*ratio_target # Identify those value which deviate away from normal 
    
    indices = np.where(temp == True) # Identify the index of those values for report generation
    
    report = list(list()) # Create an empty list of list
    for i in range(len(indices[0])):
        j = indices[0][i] # Store row value
        k = indices[1][i] # Store column value
        report_1 = ["insert_col_name",crosstab_df.index[j], 
                    "insert_col_name",crosstab_df.columns[k], 
                    format(((ratio_feature[j,k] - ratio_target[j]) * 100 / ratio_target[j])[0],'.2f') , 
                    0.0] # Create a list for each insight
        report.append(report_1) # Store all insights in a single list
        
    return report # Return the report stored as an insight
# Function to generate insights between categorical variable vs all other categorical variables

def spotIQ_cat_vs_cat(series_1,series_2):
    
    crosstab_df = pd.crosstab(series_1,series_2) # Generate a cross tab of categorical vs categorical variable
    crosstab_mat = crosstab_df.as_matrix() # Convert the crosstab df into matrix for faster computations
    
    row_sum = np.sum(crosstab_mat, axis=1, dtype=None, out=None, keepdims= True) # Calculate row-wise sum
    
    min_count = max(data_new.shape[0] * 0.4 / len(crosstab_df.index), 0.01 * data_new.shape[0]) # Calculate min value
    crosstab_mat = np.where(crosstab_mat > min_count, crosstab_mat, float("0")) # Consider only those levels which has min no of observations
    
    crosstab_mat = np.where(crosstab_mat*100/row_sum > 20, crosstab_mat, float("0"))
    
    temp = crosstab_mat > 0 # Identify high col values
    indices = np.where(temp == True) # Identify the index of those values for report generation
    
    report = list(list()) # Create an empty list of list
    for i in range(len(indices[0])):
        j = indices[0][i] # Store row value
        k = indices[1][i] # Store column value
        report_1 = ["col_1",crosstab_df.index[j], 
                    "col_2",crosstab_df.columns[k], 
                    format(((crosstab_mat[j,k]) * 100 / row_sum[j])[0],'.2f') , 
                    0.0] # Create a list for each insight
        report.append(report_1) # Store all insights in a single list
        
    return report # Return the report stored as an insight
Numerical vs Numerical
# Function that generates insights between numeric columns

def num_vs_num():
    corr_matrix = data_new[numeric_cols].corr().as_matrix() # Generate a correlation matrix
    upper_mat = np.triu(corr_matrix) # Consider only upper triangular matrix
    mat = np.logical_and(abs(upper_mat) > 0.6, upper_mat != 1) # Identify pairs with correlation > 0.6
    indices = np.where(mat == True) # Get the index of the paris
    
    report = list() # Create an empty list
    for i in range(len(indices[0])): # Loop over the correlation matrix
        report1 = [numeric_cols[indices[0][i]],"",numeric_cols[indices[1][i]],"",
                   format(abs(corr_matrix[indices[0][i],indices[1][i]]),'0.4f'),""]
        report.append(report1) # Generate report
    return report 
Categorical vs Numerical
# Function that generates insights between numeric columns and categorical columns

def cat_vs_num(factor_cols):

    report = list() # Create an empty list
    
    min_count = data_new[factor_cols].count() * 0.2 / data_new[factor_cols].nunique() # Calculate min observations required for generating insights
    agg_data = data_new.groupby([factor_cols]).mean() # Calculate mean of all numeric cols for each level
    agg_dict = agg_data.to_dict() # Convert the data frame to dictionary for faster computation
        
    for n in range(len(numeric_cols)): # Loop over numeric columns
    
        mean = np.mean(data_new[numeric_cols[n]]) # Calculate mean
        sd = np.std(data_new[numeric_cols[n]]) # Calculate standard deviation
    
        upper_bound = min(mean + 0.2*mean, max(data_new[numeric_cols[n]])) # Calculate upper boundary 
        lower_bound = max(mean - 0.2*mean, min(data_new[numeric_cols[n]])) # Calculate lower boundary 
    
        for i in range(agg_data.shape[0]): # Loop over each level
            # Calculate number of observations for each level
            length = np.count_nonzero(~np.isnan(data_new[data_new[factor_cols] == agg_data.index[i]][numeric_cols[n]]))
            
            if length > min_count: # Generate insights only if the no. of observations is more than minimum threshold
                
                mean_level = agg_dict[numeric_cols[n]][agg_data.index[i]] # Calculate mean for that level
                
                if mean_level > upper_bound: # Check if mean for that level is more than upper boundary
                    report_1 = [numeric_cols[n],"", 
                                factor_cols,agg_data.index[i], 
                                format(((mean_level - mean) * 100 / mean),'.2f') , 
                                ""] 
                    report.append(report_1) # Generate insight and create a report
                    
                elif mean_level < lower_bound: # Check if mean for that level is less than upper boundary
                    report_1 = [numeric_cols[n],"", 
                                factor_cols,agg_data.index[i], 
                                format(((mean_level - mean) * 100 / mean),'.2f') , 
                                ""]
                    report.append(report_1) # Generate insight and create a report
    
    return report # Return the results
def cat_vs_num_top_percent(series_1,num_col_list):
    
    numeric_cols = num_col_list
    
    # Calculate no. of levels for category feature
    nlevels = series_1.nunique()
    min_percent = max(round(100 * 1.5/nlevels,0),10.0) 
    
    min_count = series_1.count()
    if(min_count < data_new.shape[0] * 0.2):
        return ''
    
    agg_data = data_new.groupby(series_1).sum()[numeric_cols] # Calculate mean of all numeric cols for each level
    full_agg_data = data_new[numeric_cols].sum()
    agg_data_percent = agg_data * 100 / full_agg_data 
    #print(agg_data_percent)
    
    agg_data = np.where(agg_data_percent > min_percent, agg_data_percent, 0.0)
    #print(agg_data)
        
    temp = agg_data > 0 # Identify those value which deviate away from normal 
    indices = np.where(temp == True) # Identify the index of those values for report generation
    
    report = list(list())
    for n in range(len(numeric_cols)):
        
        index_new = np.where(indices[1] == n)[0]
        report_1 = list()
        if len(index_new) > 0:
            value_sum = 0
            all_levels = list()
            level_name = list()
            
            
            
            for i in range(len(index_new)):
                level_name = agg_data_percent.index[indices[0][index_new[i]]]
                all_levels.append(level_name)
                value_sum = value_sum + agg_data_percent.iloc[indices[0][index_new[i]],indices[1][index_new[i]]]
                
            report_1 = [ numeric_cols[n],"","insert_factor_name",all_levels,format(value_sum,'.1f') ,""]
            report.append(report_1)
        
    return report # Return the report stored as an insight
Drill down
# Function to generate insights between 2-level categorical target variable vs all other categorical variables

def cat_target_vs_cat_local(series_1,series_2):
    
    try:
        crosstab_df_target = pd.crosstab(series_1.fillna('missing'),series_2.fillna('missing'), dropna = False).as_matrix()
        row_sum_target = np.sum(crosstab_df_target, axis=1, dtype=None, out=None, keepdims= True)
        ratio_target = row_sum_target/sum(row_sum_target) # Calculate ratio of target variable w.r.t to row sums
    
        crosstab_df = pd.crosstab(series_1,series_2) # Generate a cross tab of target vs categorical variable
        crosstab_mat = crosstab_df.as_matrix() # Convert the crosstab df into matrix for faster computations
        row_sum = np.sum(crosstab_mat, axis=1, dtype=None, out=None, keepdims= True) # Calculate row-wise sum 
    
        col_sum = np.sum(crosstab_mat, axis=0, dtype=None, out=None) # Calculate column-wise sum
        '''
        Every level must have minimum number of observations to generate insight. Otherwise it is difficult
        to say whether the data spread is more of a chance or actual representation. 
    
        Min obeservations criteria is set depending on the number of levels. If the number of levels is more, 
        then min-value per level is less and viceversa
        '''
        min_count = max(data_new.shape[0] * 0.4 / len(crosstab_df.columns), 0.02 * data_new.shape[0]) # Calculate min value
        col_sum = np.where(col_sum > min_count, col_sum, float("Inf")) # Consider only those levels which has min no of observations
        ratio_feature = crosstab_mat/col_sum # Convert the observations into ratio w.r.t to column sums
    
        temp = ratio_feature > 1.2*ratio_target # Identify those value which deviate away from normal 
    
        indices = np.where(temp == True) # Identify the index of those values for report generation
    
        report = list(list()) # Create an empty list of list
        for i in range(len(indices[0])):
            j = indices[0][i] # Store row value
            k = indices[1][i] # Store column value
            report_1 = [''.join(target),crosstab_df.index[j], 
                        "insert_col_name",crosstab_df.columns[k], 
                        format(((ratio_feature[j,k] - ratio_target[j]) * 100 / ratio_target[j])[0],'.2f') , 
                        0.8] # Create a list for each insight
            report.append(report_1) # Store all insights in a single list

        return report # Return the report stored as an insight
    
    except Exception:
        return ''
Insight Generation
L0 insights - Anomaly - cat vs cat
# Loop that calls the cat_target_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = cat_target_vs_cat(data_new[target].iloc[:,0], data_new[factor_cols[i]]) # Call the function for each factor col
    
    if len(report_1) > 0: # Check if any insight is generated 
        for j in range(len(report_1)): # Store the column name in the report over a loop
            report_1[j][2] = factor_cols[i] 
        report.append(report_1)
        
report = list(chain.from_iterable(report)) # Flatten list of lists into a single list
L0_insights = insight_verbose_ratio(report)
print(L0_insights)
print("Respondents of ANDHRA PRADESH and KERALA are 25.39% and 32.63% less likely to Respond respectively")
print("Respondents of DELHI are 22.71% more likely to Respond \n")

plot_data = pd.crosstab(data_new['STATE'],data_new['flag_responded_2'])
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="State-wise Respondants",figsize=(10,6),legend=True, fontsize=12)
ax.set_xlabel("STATE",fontsize=20)
ax.set_ylabel("flag_responded_2",fontsize=20)
a = data_new[data_new['flag_responded_2'] == 0.0].groupby(['TAXPAYER_TYPE_2']).count()['flag_responded_2']
b = data_new[data_new['flag_responded_2'] == 1.0].groupby(['TAXPAYER_TYPE_2']).count()['flag_responded_2']

delete = (list(set(a.index) - set(b.index)))

a = a[~a.index.isin(delete)]
states = list(a.index)
a= np.array(a)

ind = [x for x, _ in enumerate(states)]

plt.bar(ind, a, width=0.8, label='Non-Respondants', color='blue', bottom=b)
plt.bar(ind, b, width=0.8, label='Respondants', color='green')

plt.xticks(ind, states)
plt.ylabel("Respondants count")
plt.xlabel("TAXPAYER_TYPE_2")
plt.legend(loc="upper right")
plt.title("Respondants vs TAXPAYER_TYPE_2")
plt.xticks(rotation = 90)

print("No - return taxpayers are 86.08% less likely to Respond ")
print("Non-Corporate taxpayers are 52.47% more likely to Respond ")
print("Proprietors are 38.03% more likely to Respond ")
print("Other Individual or HUF's are 46.34% more likely to Respond \n")

plt.show()
L0 insights - Anomaly - cat vs cat
# Loop that calls the cat_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
# Loop over each factor col vs factor col
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = list() # Create an empty list
    for j in range(len(factor_cols)): # Loop over the length of factor cols starting from i+1  
        if (i != j):
            report_1 = cat_vs_cat(data[factor_cols[i]], data[factor_cols[j]]) # Call the function for each factor column pair
        
            if len(report_1) > 0: # Check if any insight has been generated 
                for k in range(len(report_1)): 
                    report_1[k][0] = factor_cols[i] # Store the first factor name in the report
                    report_1[k][2] = factor_cols[j] # Store the second factor name in the report
            report.append(report_1)

report = reduce(operator.concat, report) # Flatten list of lists into a single list
insights = insight_verbose_ratio(report)
len(insights)
print("For Corporate tax payers, NON_PAN_CLASS_PRIORITY Business is much higher than average")
print("For Non-Corporate tax payers, NON_PAN_CLASS_PRIORITY Business is higher than average")
print("For Non-Corporate tax payers, NON_PAN_CLASS_PRIORITY Cash_Business is higher than average")
print("For Non-Profit Org tax payers, NON_PAN_CLASS_PRIORITY Cash_Business is much higher than average")

plot_data = pd.crosstab(data_new['TAXPAYER_TYPE_2'],data_new['NON_PAN_CLASS_PRIORITY'])
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="V comp",figsize=(15,6),legend=True, fontsize=12)
ax.set_xlabel("TAXPAYER_TYPE_2",fontsize=20)
ax.set_ylabel("NON_PAN_CLASS_PRIORITY",fontsize=20)
Univariate
temp_plot = data_new['NON_PAN_CLASS_PRIORITY'].value_counts().to_frame()

ax = temp_plot.plot(kind='bar', title ="V comp",figsize=(5,5),legend=True, fontsize=12)
ax.set_xlabel("NON_PAN_CLASS_PRIORITY",fontsize=12)
ax.set_ylabel("Count",fontsize=12)
L1 insights - Basic - cat vs cat
# Loop that calls the cat_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
# Loop over each factor col vs factor col
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = list() # Create an empty list
    for j in range(len(factor_cols)): # Loop over the length of factor cols starting from i+1  
        if i != j:
            
            report_1 = spotIQ_cat_vs_cat(data[factor_cols[i]], data[factor_cols[j]]) # Call the function for each factor column pair
        
            if len(report_1) > 0: # Check if any insight has been generated 
                for k in range(len(report_1)): 
                    report_1[k][0] = factor_cols[i] # Store the first factor name in the report
                    report_1[k][2] = factor_cols[j] # Store the second factor name in the report
            report.append(report_1)

report = reduce(operator.concat, report) # Flatten list of lists into a single list
insights = SpotIQ_insight_verbose(report)
len(insights)
print("82.72% of 'Non Tagged' NON_PAN_CLASS_PRIORITY is 'No Return' tax payers")
print("88.49% of 'Non Tagged' NON_PAN_CLASS_PRIORITY is 'Other Individual or HUF' tax payers")
print("25.55% of 'Business' NON_PAN_CLASS_PRIORITY is 'Proprietor' tax payers")
print("62.65% of 'Non Tagged' NON_PAN_CLASS_PRIORITY is 'Proprietor' tax payers")
print("21.27% of 'Business' NON_PAN_CLASS_PRIORITY is 'Proprietor (ITR 4S)' tax payers")
print("68.14% of 'Non Tagged' NON_PAN_CLASS_PRIORITY is 'Proprietor (ITR 4S)' tax payers")

plot_data = pd.crosstab(data_new['TAXPAYER_TYPE_2'],data_new['NON_PAN_CLASS_PRIORITY'])
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="V comp",figsize=(15,6),legend=True, fontsize=12)
ax.set_xlabel("TAXPAYER_TYPE_2",fontsize=20)
ax.set_ylabel("NON_PAN_CLASS_PRIORITY",fontsize=20)
L0 insight - num vs num
# Calling num_vs_num function
report = num_vs_num() 
insights = insight_verbose_num_vs_num(report)
print(insights)
x = np.array(pd.Series(data_new['TOTAL_CASH_DEPOSITED_POST_DEM']))
y = np.array(pd.Series(data_new['Num_OF_ACCOUNTS']))

print(insights[0][10])

# Plot
plt.scatter(x, y, alpha=0.5)
plt.title('TOTAL_CASH_DEPOSITED_POST_DEM vs Num_OF_ACCOUNTS')
plt.xlabel('TOTAL_CASH_DEPOSITED_POST_DEM')
plt.ylabel('Num_OF_ACCOUNTS')

m, b = np.polyfit(x, y, 1)
plt.plot(x, y, '.')
plt.plot(x, m*x + b, '-')
L0 insights - cat vs num
report = [cat_vs_num(x) for x in factor_cols]
report = reduce(operator.concat, report)
insights = insight_verbose_cat_vs_num(report)
insights
print(insights[0][1])

import seaborn as sns
df= data[['PAN_AGE', 'TAXPAYER_TYPE_2']]
dd=pd.melt(df,id_vars=['TAXPAYER_TYPE_2'],value_vars=['PAN_AGE'])
g = sns.boxplot(x='TAXPAYER_TYPE_2',y='value',data=dd , fliersize=2 )
g.set_xticklabels(g.get_xticklabels(),rotation=90)
L1 insights - cat vs num
report = list()
factor_cols_1 = ['TAXPAYER_TYPE_2']
numeric_cols_1 = numeric_cols

for i in range(len(factor_cols_1)):
    report_1 = list()
    
    report_1 = cat_vs_num_top_percent(data_new[factor_cols_1[i]], numeric_cols_1)
      
    if len(report_1) > 0: # Check if any insight has been generated 
        for k in range(len(report_1)): 
            if len(report_1[k]) > 0:
                report_1[k][2] = factor_cols_1[i] # Store the first factor name in the report
        report.append(report_1)

report = reduce(operator.concat, report)
insights = insight_verbose_cat_vs_num_top_percent(report)
len(insights)
print(insights[0][0])

plot_data = data_new.groupby('TAXPAYER_TYPE_2').sum()['TOTAL_CASH_DEPOSITED_POST_DEM']
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="Sum of TOTAL_CASH_DEPOSITED_POST_DEM for each TAXPAYER_TYPE_2",
                    figsize=(15,6),legend=True, fontsize=12)
ax.set_xlabel("TAXPAYER_TYPE_2",fontsize=20)
ax.set_ylabel("TOTAL_CASH_DEPOSITED_POST_DEM",fontsize=20)
Horizontal Bar Graph
print(insights[0][4])

plot_data = data.loc[data['Entity_ID'].isin(['ABLPV9737O', 'ADIFA0923N', 'AGJYV1680P', 'AJWDK8924Y','GODBW0808W','TGYRG7969F'])]
plot_data = plot_data.groupby('Entity_ID').sum()['Total_Income']
plot_data = plot_data.sort_values(axis = 0, na_position = 'first' , ascending = True)

ax = plot_data.plot(kind='barh', title ="Total_Income for each Entity_ID",
                    figsize=(15,6),legend=True, fontsize=12)
ax.set_ylabel("Entity_ID",fontsize=20)
ax.set_xlabel("Total_Income",fontsize=20)
ax.ticklabel_format(useOffset=False, style='plain', axis='x') 
Cat vs 2 Num
num_1 = 'Total_Income'
num_2 = 'Income_Tax'

factor_cols_1 = ['Entity_ID']

#print(data_new)
temp_data = data_new.groupby(factor_cols_1).sum()[[num_1,num_2]]
temp_data = temp_data.reset_index()

temp_data['num_ratio'] = temp_data[num_1]/temp_data[num_2]

numeric_cols_1 = numeric_cols
numeric_cols = ['num_ratio']

data_backup = data_new.copy()
data_new = temp_data.copy()

report = [cat_vs_num(x) for x in factor_cols_1]
report = reduce(operator.concat, report)
insights = insight_verbose_cat_vs_2_num(report, num_1, num_2)
print(insights)

numeric_cols = numeric_cols_1
data_new = data_backup.copy()
Drill down
drill_down_data = data_new[data_new['TAXPAYER_TYPE_2'] == 'Proprietor']
drill_down_data = data_new.loc[data['TAXPAYER_TYPE_2'].isin(['Proprietor'])]
L2 insights - Anomaly - cat target vs cat - global
temp = data_new.copy()
data_new = drill_down_data.copy()

# Loop that calls the cat_target_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = cat_target_vs_cat(data_new[target].iloc[:,0], data_new[factor_cols[i]]) # Call the function for each factor col
    
    if len(report_1) > 0: # Check if any insight is generated 
        for j in range(len(report_1)): # Store the column name in the report over a loop
            report_1[j][2] = factor_cols[i] 
        report.append(report_1)
        
report = list(chain.from_iterable(report)) # Flatten list of lists into a single list
insights = insight_verbose_ratio(report)
len(insights)
print("For Proprietors:\n" )
print("Tamil Nadu tax payers are 44.21% less likely to respond")
print("105.51% tax payers are less likely to respond if YEARS_NOT_FILED is 2")
print("for AO_NO 11.0, proprietors are 65.87% less likely to respond")

plot_data = pd.crosstab(data_new['AO_NO'],data_new['flag_responded_2'])
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="V comp",figsize=(15,6),legend=True, fontsize=12)
ax.set_xlabel("YEARS_NOT_FILED",fontsize=20)
ax.set_ylabel("flag_responded_2",fontsize=20)
L2 insights - Anomaly - cat target vs cat - local
# Loop that calls the cat_target_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = cat_target_vs_cat_local(data_new[target].iloc[:,0], data_new[factor_cols[i]]) # Call the function for each factor col
    
    if len(report_1) > 0: # Check if any insight is generated 
        for j in range(len(report_1)): # Store the column name in the report over a loop
            report_1[j][2] = factor_cols[i] 
        report.append(report_1)
        
report = list(chain.from_iterable(report)) # Flatten list of lists into a single list
insights = insight_verbose_ratio(report)
len(insights)
L2 insights - Anomaly - cat vs num
report = [cat_vs_num(x) for x in factor_cols]
report = reduce(operator.concat, report)
insights = insight_verbose_cat_vs_num(report)
insights
L2 insights - Anomaly - cat vs cat - global
# Loop that calls the cat_vs_cat function iteratively for all factor cols

report = list() # Create an empty list
# Loop over each factor col vs factor col
for i in range(len(factor_cols)): # Loop over the length of factor cols
    report_1 = list() # Create an empty list
    for j in range(len(factor_cols)): # Loop over the length of factor cols starting from i+1  
        if (i != j):
            report_1 = cat_vs_cat(data_new[factor_cols[i]], data_new[factor_cols[j]]) # Call the function for each factor column pair
        
            if len(report_1) > 0: # Check if any insight has been generated 
                for k in range(len(report_1)): 
                    report_1[k][0] = factor_cols[i] # Store the first factor name in the report
                    report_1[k][2] = factor_cols[j] # Store the second factor name in the report
            report.append(report_1)

report = reduce(operator.concat, report) # Flatten list of lists into a single list
insights = insight_verbose_ratio(report)
len(insights)
print("For proprietors,\n ")
print("Respondents of type Business for NON_PAN_CLASS_PRIORITY are 45.35% higher for the STATE of WEST BENGAL")
print("Respondents of type Cash_Business for NON_PAN_CLASS_PRIORITY are 38.31% higher for the STATE of RAJASTHAN")

plot_data = pd.crosstab(data_new['STATE'],data_new['NON_PAN_CLASS_PRIORITY'])
import matplotlib.pyplot as plt
ax = plot_data.plot(kind='bar', title ="V comp",figsize=(15,6),legend=True, fontsize=12)
ax.set_xlabel("STATE",fontsize=20)
ax.set_ylabel("NON_PAN_CLASS_PRIORITY",fontsize=20)
data_new = temp.copy()
Drill down with new target
#data_new['Highest_Qualification'].value_counts()
drill_down_data = data_new.loc[data['TAXPAYER_TYPE_2'].isin(['Proprietor'])]
drill_down_data = drill_down_data.loc[drill_down_data[target].iloc[:,0] == 1]
temp = data_new.copy()
data_new = drill_down_data.copy()
# Loop that calls the cat_target_vs_cat function iteratively for all factor cols
factor_cols_1 = ['STATE']
target_new = ['NON_PAN_CLASS_PRIORITY']

report = list() # Create an empty list
for i in range(len(factor_cols_1)): # Loop over the length of factor cols
    report_1 = cat_vs_cat(data_new[target_new].iloc[:,0], data_new[factor_cols_1[i]]) # Call the function for each factor col
    
    if len(report_1) > 0: # Check if any insight is generated 
        for j in range(len(report_1)): # Store the column name in the report over a loop
            report_1[j][2] = factor_cols_1[i] 
            report_1[j][0] = target_new[0]
        report.append(report_1)
        
report = list(chain.from_iterable(report)) # Flatten list of lists into a single list
insights = insight_verbose_ratio(report)
insights
Data Preparation
Outlier Treatment
# Outlier treatment using IQR method

def outliers_iqr(ys):
    quartile_1, quartile_3 = np.nanpercentile(ys, [25, 75]) # Get the values of 1st and 3rd quartile ignoring NaNs
    iqr = quartile_3 - quartile_1 # Calculate IQR value
    lower_bound = max(quartile_1 - (iqr * 1.5),min(ys)) # Calculate lower boundary
    upper_bound = min(quartile_3 + (iqr * 1.5),max(ys)) # Calculate upper boundary
    
    np.seterr(invalid='ignore')
    ys = np.where(ys > upper_bound, upper_bound,ys) # If the value is more than upper boundary, replace with upper boundary
    ys = np.where(ys < lower_bound, lower_bound,ys) # If the value is lesser than lower boundary, replace with lower boundary
    
    return pd.Series(ys)

data_outlier_treated = data_new[numeric_cols].apply(lambda x: outliers_iqr(x)) # Call outliers_iqr method only for numeric cols

# Combine factor columns
data_outlier_treated = pd.concat([data_new[factor_cols].reset_index(drop=True),data_outlier_treated], axis=1)
# Convert categorical values to numeric using label encoder

for f in list(data_new.columns):
    if f in factor_cols:
        lbl = LabelEncoder()
        try:
            lbl.fit(list(data_new[f].values) + list(test[f].values))
            data_new[f] = lbl.transform(list(data_new[f].values))
            test[f] = lbl.transform(list(test[f].values))
        except NameError:
            lbl.fit(list(data_new[f].values)) 
            data_new[f] = lbl.transform(list(data_new[f].values))
Missing Value imputation
# Missing values are handled efficiently by xgboost. Hence replace missing values with any numeric value (here, -9999)

data_new = data_new.fillna(-9999) # Replace all NAs with -9999

try:
    test = test.fillna(-9999) # Replace all NAs with -9999 for test dataset
    
    y_train = data_new[target].values # Store the target values in an array for train dataset
    y_test = test[target].values # Store the target values in an array for test dataset
    X_train = data_new.drop(target,axis= 1).values # Exclude target values and store all other variables for train dataset
    X_test = test.drop(target,axis= 1).values # Exclude target values and store all other variables for test dataset
    
except NameError:   
    y = data_new[target].values # Store the target values in an array
    X = data_new.drop(target,axis= 1).values # Exclude target values and store all other variables in array of arrays

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.1, random_state=10) # Split into train(90%) and test(10%)
   
Model Building
# Create data matrix with parameter for missing value
dtrain = xgb.DMatrix(X_train, label=y_train, missing= -9999) #DMatrix for training dataset
dtest = xgb.DMatrix(X_test, label=y_test, missing= -9999) #DMatrix for testing dataset
# Set default parameters
params = {
    # Parameters that we are going to tune.
    'max_depth':6,
    'min_child_weight': 1,
    'eta':.05,
    'subsample': 1,
    'colsample_bytree': 1,
    'eval_metric' : 'auc',
    # Other parameters
    'objective':'reg:logistic'
}

num_boost_round = 1000
Grid Search
# Passing parameters for gridsearch

#gridsearch_params = [
#    (max_depth, min_child_weight, eta, subsample, colsample)
#    for max_depth in range(3,11)
#    for min_child_weight in range(1,11)
#    for eta in [.2, .1, .05, .01]
#    for subsample in [i/10. for i in range(6,11)]
#    for colsample in [i/10. for i in range(6,11)]
#]
# Grid search to find best parameters by maximizing auc

#start_time = time.time() # Note starting time
#
#max_auc = float("0") # Initialize max_auc to zero
#best_params = None # Initialize best_params to none
#
## We start by the smallest values and go down to the largest value
#for max_depth, min_child_weight, eta, subsample, colsample in gridsearch_params:
#    
#    print("CV with max_depth={}, min_child_weight={}, eta={}, subsample={}, colsample={}".format(
#        max_depth, min_child_weight, eta, subsample, colsample))
#
#    # We update our parameters
#    params['subsample'] = subsample
#    params['colsample_bytree'] = colsample
#    params['eta'] = eta
#    params['max_depth'] = max_depth
#    params['min_child_weight'] = min_child_weight
#
#    # Run CV
#    cv_results = xgb.cv(
#        params,
#        dtrain,
#        num_boost_round=num_boost_round,
#        seed=10,
#        maximize=True,
#        nfold=5,
#        metrics={'auc'},
#        early_stopping_rounds=10
#    )
#
#    # Update best score
#    mean_auc = cv_results['test-auc-mean'].max()
#    boost_rounds = cv_results['test-auc-mean'].argmax()
#    
#    print("\tauc {} for {} rounds".format(mean_auc, boost_rounds))
#    
#    if mean_auc > max_auc:
#        max_auc = mean_auc
#        best_params = (subsample,colsample,eta,max_depth,min_child_weight)
#
#        
## Display best parameters        
#print("Best params: Subsample: {}, colsample: {}, eta: {}, max_depth: {} ,min_child_weight: {} auc: {}, " \
#      .format(best_params[0], best_params[1], best_params[2], best_params[3],
#                                            best_params[4], max_auc))
#
#end_time = time.time() # Note end time
#
## Display total time taken to train our cv based grid search
#print("Total time taken for tuning hyper parameters: " +str(round((end_time - start_time)/60,2)) + " mins")
#best_params
#
##{'colsample_bytree': 1,
## 'eta': 0.05,
## 'eval_metric': 'auc',
## 'max_depth': 6,
## 'min_child_weight': 1,
## 'objective': 'reg:logistic',
## 'subsample': 1}
# Updating parameters to best parameters for model building

#params['subsample'] = best_params[0] #0.6
#params['colsample'] = best_params[1] #0.6
#params['eta'] = best_params[2] #0.05
#params['max_depth'] = best_params[3] #4
#params['min_child_weight'] = best_params[4] #5
Building xgboost Model
# Train xgboost model with the best hyper parameters
model = xgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    maximize = True,
    evals=[(dtest, "Test")],
    verbose_eval = 1000,
    early_stopping_rounds=100
)
# Calculate and display model performance
pred_values = np.where(model.predict(dtest) > 0.5,1,0) # Convert probabilities of test dataset predictions to classes
print("Accuracy: " + str(round(accuracy_score(pred_values,y_test),2))) # Display accuracy
Get feature importance
# get the fscore - feature importance and plot graph
fscore = model.get_fscore() 
xgb.plot_importance(model, max_num_features= 20, height=0.5)
plt.show()
# Function to map fscore with feature name
def get_xgb_imp(xgb, feat_names):
    imp_vals = xgb.get_fscore() # Get fscore
    imp_dict = {feat_names[i]:float(imp_vals.get('f'+str(i),0.)) 
                for i in range(len(feat_names))} # create a dictionary of feature name and its fscore
    return {k:v for k,v in imp_dict.items()} # Return the dictionary

imp_features = get_xgb_imp(model,list(data_new.drop(target,axis= 1).columns)) # Call the function
plt.barh(range(len(imp_features)), list(imp_features.values())) # Plot the graph of imp features
plt.yticks(range(len(imp_features)), list(imp_features.keys())) # Label
plt.show()