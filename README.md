# Linear Regression from Scratch: Car Price Prediction

[فارسی](README.fa.md)

In continuation of my deep dive into linear regression from scratch, which started with [house price prediction](https://github.com/MuhamadEslami/linear-regression-from-scratch), I repeated the process on harder data. This time the data is messier, and the test set comes from a completely different dataset. The rule stayed the same: no machine learning libraries, only NumPy and Pandas for computation and Matplotlib for plots.

**Final result on the test set:** R² of 0.501, and an average error 44.1% lower than simply predicting the mean price. The typical error is still large, about 40% of the mean test price, so this is a rough estimator, not a precise one.

![Test error vs. mean baseline](images/error_vs_baseline.png)

## 1. Goal

The first project taught me how to build and evaluate a linear regression properly. In this one I wanted to repeat the whole process on a harder problem: real-world data with plenty of text that had to be turned into numbers, and a test set that comes from a different dataset than the one I trained on.

I wanted to see what changes when the data is messy, and whether the workflow from the first project still holds up. As before, I wrote every part myself so I could understand it from start to finish.

## 2. Data

I used two separate public Cars Prices datasets.

**Dataset 1 (training and validation):** 8,128 rows and 13 columns:

`name`, `year`, `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `mileage`, `engine`, `max_power`, `torque`, `seats`

After cleaning, 7,864 rows were left. I split them into **Train (5,241 rows)** and **Validation (2,623 rows)**.

**Dataset 2 (test):** 2,059 rows and 21 columns. The ones I used are:

`Price`, `Year`, `Kilometer`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`, `Engine`, `Max_Power`, `Max_Torque`, `Seating_Capacity`

After cleaning, 1,874 rows were left. The model never saw this dataset until the final evaluation.

### Cleaning the data

The raw data was the main challenge of this project. Almost every column needed some work:

- **Different column names.** The second dataset used different names, so I created new columns with the same names as in the first dataset and copied the information into them. This way the same functions work on both datasets.
- **`torque`.** The values are text in several formats, for example `320Nm@ 1700-2700rpm`, ranges written with `~`, `+/-` tolerances and `kgm at ... rpm`. I kept only the rpm part as a number, and when a range was given I used the average of the two values.
- **`engine` and `max_power`.** These contain units (like `1493 CC` and `100 bhp`), so I extracted the number from each one.
- **`owner`.** It has three values. I moved "third owner" into a new column, `owner-third`, and then converted both `owner` and `owner-third` to 0 and 1.
- **`fuel`, `seller_type` and `transmission`.** Each one was converted to 0 and 1.
- **`year`.** I replaced it with the age of the car, measured against the newest year in each dataset: the newest car gets age 0, a car one year older gets 1, and so on. The reference year is calculated separately for each dataset.
- **Missing or unreadable values.** I removed those rows. Dataset 1 went from 8,128 to 7,864 rows, and dataset 2 from 2,059 to 1,874 rows.
- **Left out.** The car name (and the `Make` and `Model` columns in dataset 2) and `mileage` were not used as features.

## 3. Method

The model, the cost function and gradient descent are the same as in the house price project (learning rate 0.01, 100,000 iterations):

$$\hat{y} = Xw + b, \qquad J(w,b) = \frac{1}{2n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$$

$$w \leftarrow w - \alpha\,\frac{1}{n}X^\top(\hat{y} - y), \qquad b \leftarrow b - \alpha\,\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)$$

- **Normalization:** Z-score standardization. The mean and standard deviation of every feature, and of the price, come from the Train set only and are applied to Validation and Test, so nothing from those sets leaks into the model. This matters even more here, because the test set is a different dataset.
- **Cost function:** mean squared error.
- **Choosing features:** I added the features one at a time and compared R² on Train and Validation after each step.
- **Final evaluation on Test:** R², mean absolute error (MAE), the error relative to the mean price, and a comparison with a *mean baseline*, a model that always predicts the mean Train price.

## 4. Experiments

I started with `year` and `km_driven`, and then added the other features one at a time, tracking R² on Train and Validation after every change.

| Step | Change | Train R² | Val R² |
|---|---|---|---|
| 1 | `year` | 0.151 | 0.162 |
| 2 | `km_driven` | 0.054 | 0.030 |
| 3 | `year` + `km_driven` | 0.155 | 0.155 |
| 4 | + `fuel` | 0.204 | 0.172 |
| 5 | + `seller_type` | 0.291 | 0.288 |
| 6 | + `transmission` | 0.460 | 0.466 |
| 7 | + `owner` | 0.460 | 0.467 |
| 8 | + `owner-third` | 0.460 | 0.467 |
| 9 | + `engine` | 0.535 | 0.505 |
| 10 | + `max_power` | 0.656 | 0.630 |
| 11 | + `torque` | 0.669 | 0.635 |
| 12 | + `seats` | 0.671 | 0.636 |

![R² by experiment step](images/r2_progress.png)

Steps 1 and 2 each use a single feature, and step 3 puts them together. The final model uses all 11 features: `year`, `km_driven`, `fuel`, `seller_type`, `transmission`, `owner`, `owner-third`, `engine`, `max_power`, `torque` and `seats`.

What I noticed:

- **The biggest jumps** came from `transmission` (Val R² from 0.288 to 0.466), then `max_power` (0.505 to 0.630) and `seller_type` (0.172 to 0.288).
- **`km_driven` alone is weak** (Val R² of 0.030), and next to `year` it added nothing (0.162 to 0.155). They probably overlap a lot.
- **`owner`, `owner-third` and `seats`** each changed R² by less than 0.002, so they add almost nothing. I kept them in the final list.
- **The gap between Train and Validation** grew to about 0.035 in the last steps. That is small, so I don't see real overfitting.
- The Validation set here has 2,623 rows, much bigger than in the house price project, so differences of a few thousandths are less noisy. Anything below about 0.002 is still effectively nothing.

## 5. Results

I evaluated the final model on dataset 2 (1,874 rows), which it had never seen:

| Metric (Test set) | Value |
|---|---|
| R² | 0.501 |
| Model MAE (mean absolute error) | 690,093 |
| Relative error (MAE / mean test price) | 40.2% |
| Mean baseline MAE | 1,234,767 |
| Improvement over the baseline | 44.1% |

The *mean baseline* is a model that always predicts the mean Train price. The model's average error is 44.1% lower than the baseline's.

But the result is weaker than on Validation (R² of 0.501 instead of 0.636), and the typical error is still about 40% of the mean test price. So the model captures the main trends, but it is a rough estimator and not a precise one.

I haven't investigated why the result dropped. One possible reason is that the two datasets differ (time period, region, how the values were recorded). Another is my car age: it is measured against the newest year of each dataset separately, so the same age can mean a different real age in each dataset.

![R² by experiment step](images/r2_progress.png)

## 6. Limitations

- **The model is linear.** It can't follow nonlinear effects. For example, the price of a car probably drops faster in the first years than later, and a straight line can't capture that.
- **Train and Validation come from one dataset, Test from another.** So the Test result also depends on how similar the two datasets are. The drop from 0.636 on Validation to 0.501 on Test is probably related to that, but I haven't checked.
- **Car age uses a different reference year in each dataset.** If the two datasets cover different periods, the same age means a different real age, which can affect the Test result.
- **Rows were removed.** About 3% of dataset 1 and about 9% of dataset 2 were dropped because of missing or unreadable values. That may have changed the results a little.
- **Some features are probably correlated.** `engine`, `max_power` and `torque` likely move together, which makes the weight of each one hard to interpret on its own.
- **The name and brand of the car were not used,** although they probably affect the price.
- **No regularization or cross-validation.** I hadn't learned them yet, so I deliberately left them out instead of adding something I didn't understand.

## 7. Next steps

- **Improve this project once I've learned the topics:** L2 regularization and K-fold cross-validation.
- **Fix the car age:** measure it against one fixed reference year in both datasets and check whether the Test result changes.
- **A stronger model:** build a nonlinear model (for example, a simple neural network) from scratch and compare it with the linear model on both the house and the car data.
- **Use the brand** (the first word of `name`, or the `Make` column) as a feature.
- **Plots:** draw predicted vs. actual prices and the residuals on the Test set, to see in which price range the model makes the biggest mistakes.
- **Next project:** logistic regression from scratch for a classification problem.

## Project structure

```
.
├── README.md
├── README.fa.md
├── MyFunctions.py          # cost, gradient descent, matrix builder, R²
├── Car Pricing.ipynb       # data cleaning, training and evaluation
└── images/
    ├── r2_progress.png
    └── error_vs_baseline.png
```

## How to run

1. Install the requirements: `pip install numpy pandas matplotlib`
2. The two dataset files are not included in this repo. The notebook reads `Train & Valuation.csv` (dataset 1) and `test.csv` (dataset 2) from the same folder.
3. Open `Car Pricing.ipynb` and run all cells.
