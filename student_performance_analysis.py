"""
============================================================
Project Name : Student Performance Analysis using NumPy
Author       : Jaypal Birla
Language     : Python
Library      : NumPy
Description  :
Analyze student performance using NumPy by performing
student-wise analysis, subject-wise analysis,
grading, pass/fail evaluation,
statistical analysis, and ranking.
============================================================
"""

import numpy as np

# Define student IDs from 1001 to 1015
student_ids = np.arange(1001, 1016)

# Define student marks for 5 subjects
marks = np.array([
    [78, 85, 91, 67, 88],
    [56, 72, 64, 59, 61],
    [90, 94, 89, 96, 92],
    [35, 42, 38, 40, 45],
    [66, 71, 69, 73, 68],
    [88, 90, 84, 86, 91],
    [49, 55, 58, 52, 60],
    [77, 81, 79, 83, 80],
    [92, 95, 97, 94, 96],
    [61, 64, 66, 68, 70],
    [45, 48, 50, 52, 54],
    [73, 76, 74, 71, 75],
    [81, 84, 83, 85, 82],
    [39, 36, 41, 44, 38],
    [68, 70, 72, 74, 69]
])

# Define subject names corresponding to the columns in the marks array
subjects = np.array([
    "Math",
    "Science",
    "English",
    "Computer",
    "Hindi"
])

# ============================================================
# PART 1 : DATASET INFORMATION
# ============================================================
print("============================================================")
print("PART 1 : DATASET INFORMATION")
print("============================================================")

# Extract dataset properties to understand the underlying structure
shape = marks.shape
size = marks.size
dimensions = marks.ndim
data_type = marks.dtype

print(f"Shape                         : {shape}")
print(f"Size                          : {size}")
print(f"Dimensions                    : {dimensions}")
print(f"Data Type                     : {data_type}\n")
   

# ============================================================
# PART 2 : STUDENT ANALYSIS
# ============================================================
print("============================================================")
print("PART 2 : STUDENT ANALYSIS")
print("============================================================")

# Calculate aggregate metrics for each student across all subjects
total_marks = np.sum(marks, axis=1)
average_marks = np.mean(marks, axis=1)

# Identify the highest scoring student using argmax to fetch the original ID
index_highest = np.argmax(total_marks)
highest_marks_student = student_ids[index_highest]

# Identify the lowest scoring student using argmin to fetch the original ID
index_lowest = np.argmin(total_marks)
lowest_marks_student = student_ids[index_lowest]

# Printed with rounded decimals for visual clarity
print(f"Total Marks of Each Student   : {total_marks}")
print(f"Average Marks of Each Student : {np.round(average_marks, 2)}")
print(f"Highest Scoring Student ID    : {highest_marks_student}")
print(f"Lowest Scoring Student ID     : {lowest_marks_student}\n")


# ============================================================
# PART 3 : SUBJECT ANALYSIS
# ============================================================
print("============================================================")
print("PART 3 : SUBJECT ANALYSIS")
print("============================================================")

# Calculate aggregate metrics for each subject across all students
average_marks_each_subject = marks.mean(axis=0)
highest_marks_each_subject = marks.max(axis=0)
lowest_marks_each_subject = marks.min(axis=0)

# Map the highest and lowest subject averages to their respective string labels
index_highest_average = np.argmax(average_marks_each_subject)
highest_average_subject = subjects[index_highest_average]

index_lowest_average = np.argmin(average_marks_each_subject)
lowest_average_subject = subjects[index_lowest_average]

print(f"Average Marks per Subject     : {np.round(average_marks_each_subject, 2)}")
print(f"Highest Marks per Subject     : {highest_marks_each_subject}")
print(f"Lowest Marks per Subject      : {lowest_marks_each_subject}")
print(f"Highest Average Mark Subject  : {highest_average_subject}")
print(f"Lowest Average Mark Subject   : {lowest_average_subject}\n")


# ============================================================
# PART 4 : PASS / FAIL ANALYSIS
# ============================================================
print("============================================================")
print("PART 4 : PASS / FAIL ANALYSIS")
print("============================================================")

# Business Rule: A student passes only if all subjects >= 40.
pass_condition = np.all(marks >= 40, axis=1)
fail_condition = np.any(marks < 40, axis=1)

# Count the boolean arrays to get totals
pass_students_count = np.sum(pass_condition)
fail_students_count = np.sum(fail_condition)

# Extract the specific IDs of the students who failed
failed_student_ids = student_ids[fail_condition]

print(f"Total Pass Students           : {pass_students_count}")
print(f"Total Fail Students           : {fail_students_count}")
print(f"IDs of Failed Students        : {failed_student_ids}\n")


# ============================================================
# PART 5 : GRADE ASSIGNMENT
# ============================================================
print("============================================================")
print("PART 5 : GRADE ASSIGNMENT")
print("============================================================")

# Assign grades based on overall average using nested np.where().
# Note: Average marks have already been calculated.
grades = np.where(average_marks >= 90, "A+",
         np.where(average_marks >= 80, "A",
         np.where(average_marks >= 70, "B",
         np.where(average_marks >= 60, "C", "D"))))

print(f"Student IDs                   : {student_ids}")
print(f"All Grades                    : {grades}\n")


# ============================================================
# PART 6 : STATISTICAL ANALYSIS
# ============================================================
print("============================================================")
print("PART 6 : STATISTICAL ANALYSIS")
print("============================================================")

# Compute global statistical performance metrics for the entire dataset
overall_highest_mark = marks.max()
overall_lowest_mark = marks.min()
overall_average_marks = marks.mean()

print(f"Overall Highest Mark          : {overall_highest_mark}")
print(f"Overall Lowest Mark           : {overall_lowest_mark}")
print(f"Overall Average Marks         : {overall_average_marks:.2f}\n")


# ============================================================
# PART 7 : SORTING & RANKING
# ============================================================
print("============================================================")
print("PART 7 : SORTING & RANKING")
print("============================================================")

# Sort and isolate data distribution
sorted_total_marks = np.sort(total_marks)
unique_total_marks = np.unique(total_marks)

# Filter out students with an average above 75 to evaluate their size
high_average_students = average_marks[average_marks > 75]
students_above_75_count = high_average_students.size

# Discover the original index of the highest scorer (topper)
sorted_indices = np.argsort(total_marks)
topper_original_index = sorted_indices[-1]

print(f"Sorted Total Marks            : {sorted_total_marks}")
print(f"Unique Total Marks            : {unique_total_marks}")
print(f"Students with Average > 75    : {students_above_75_count}")
print(f"Original Index of Topper      : {topper_original_index}\n")