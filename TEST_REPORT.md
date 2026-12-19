# Week 3 – Test Report

## 1. Testing Overview

The supervised machine learning program was tested using Python's built-in `unittest` framework.

The tests check prediction output, classification categories, accuracy values, and empty input handling.

## 2. Test Cases

| Test Case | Description | Expected Result | Status |
|---|---|---|---|
| Prediction Shape | Checks whether the number of predictions matches the test samples. | Matching output lengths | PASS |
| Prediction Classes | Checks whether predictions belong to valid Wine categories (0, 1, or 2). | Only valid categories | PASS |
| Accuracy Range | Checks whether accuracy is between 0 and 1. | Valid accuracy value | PASS |
| Empty Input | Checks model behaviour when empty input is provided. | Raises ValueError | PASS |

## 3. Test Execution

Command used:

py -m unittest discover -s tests -v

Actual output:
Ran 4 tests in 0.081s

OK

## 4. Test Summary

- Total test cases: 4
- Passed: 4
- Failed: 0
- Errors: 0

**Overall Result: PASS**

## 5. Conclusion

All four unit tests executed successfully. The tests confirmed that the classification model produces correctly sized predictions, returns valid categories, calculates accuracy within the expected range, and handles empty input by raising a ValueError.