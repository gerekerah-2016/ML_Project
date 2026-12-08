# When does soft routing improve a decision tree?

Machine Learning, Assignment 1 · Ben-Gurion University of the Negev  
Gebreslassie Teklu Reda (850170440) and Gilad Sarusi (204757983)  
Submission date: 13 December 2026

Does a tree make better predictions when a case can follow both branches of a split? Compared with sending it down one path, adaptive routing improved ranking on {{auc_wins}} classification tasks and lowered mean squared error on {{mse_wins}} regression tasks. The advantage was less consistent for exact labels and absolute errors.

## What changes at a split?

**Hard tree.** One path leads to one leaf. For example, a house just above a floor-area threshold goes to the same side as a much larger house.

**Fixed soft tree (Tasks 1 and 2).** At every split, the observation takes the opposite branch with probability $\alpha = 0.10$. We average $n = 100$ paths. For classification we average the leaves’ class probabilities and choose the most probable label. For regression we average the leaves’ numeric predictions. The **tuned** version selects $\alpha$ by inner cross-validation.

**Adaptive tree (Task 3).** A house close to the threshold can draw on sales on both sides. The model also allows more mixing when few training cases reached the split. If $t$ is the threshold, $x$ the feature value, $s$ its local standard deviation and $N$ the node’s training count, the probability of going left is

$$P(\text{left}) = \Phi\left(\frac{t-x}{s\sqrt{\tau^2+\lambda/N}}\right).$$

Here $\Phi$ is the standard normal cumulative distribution function. The parameter $\tau$ controls smoothing near the threshold and $\lambda$ controls the additional smoothing in small nodes. Multiplying branch probabilities gives each leaf’s weight. The adaptive tree averages the leaves exactly.

![](figures/fig0_routing_probability.png){width=5.3in}

**Interpretation.** At the threshold, the adaptive tree splits its weight equally. Farther away, it increasingly favors one branch. With fewer training cases, it shares weight across a wider range.

## How was prediction tested?

Each task used five held-out folds, repeated twice. Classification folds preserved class proportions. Within each training split we learned the missing-data and encoding rules. Three inner folds selected settings using the mean of accuracy and AUC for classification, or mean squared error for regression.

**Interpretation.** Every method faced the same held-out cases and used the same fitted splits. The comparisons measure what changes when predictions can draw on several leaves of one tree.

<!-- page -->

# What does each dataset measure?

The 11 datasets give us 12 prediction tasks. Five have a class label, five have a numeric outcome, and white wine supports both. Counts below are the records used in this project. Each dataset name links to its documentation.

| Dataset (records) | What one record describes | What the tree predicts |
|:-------------------------|:--------------------------------------------|:---------------------------------|
| [Adult income](https://archive.ics.uci.edu/dataset/2/adult) ({{clf_info.Adult.n:,}}) | One person in a census sample, with education, occupation and weekly hours worked. The sample preserves the original income-group proportions. | Whether annual income exceeded $50,000. |
| [Caravan insurance](https://rdrr.io/cran/ISLR/man/Caravan.html) ({{clf_info.Caravan.n:,}}) | One insurance customer, with existing policies and characteristics of the area where they live. | Whether the customer bought caravan insurance. |
| [Telecom churn](https://modeldata.tidymodels.org/reference/mlc_churn.html) ({{clf_info.Churn.n:,}}) | One simulated phone account, with plan type, call minutes and customer-service calls. | Whether the customer left the provider. |
| [Cell images](https://modeldata.tidymodels.org/reference/cells.html) ({{clf_info.Cells.n:,}}) | One cell in a microscope image, described by its shape, size and brightness. | Whether the imaging software correctly outlined the cell. |
| [Handwritten digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) ({{clf_info.Digits-10cls.n:,}}) | One handwritten digit represented by the brightness of 64 pixels in an 8 × 8 image. | Which digit was written (0–9). |
| [White wine](https://archive.ics.uci.edu/dataset/186/wine+quality) ({{clf_info.WineQuality-7cls.n:,}}) | One Portuguese white-wine sample, with 11 chemical measurements including acidity, residual sugar and alcohol. | The tasters’ quality rating (3–9 in this sample), treated as a class or a numeric score. |
| [Ames housing](https://modeldata.tidymodels.org/reference/ames.html) ({{reg_info.AmesHousing.n:,}}) | One property sale in Ames, Iowa, with neighborhood, living area and year built. | The natural log of the sale price in dollars. |
| [Communities and Crime](https://archive.ics.uci.edu/dataset/211/communities+and+crime+unnormalized) ({{reg_info.CommunitiesCrime.n:,}}) | One U.S. community, with measures such as population density, median income and unemployment. | Reported violent crimes per 100,000 residents. |
| [Food deliveries](https://modeldata.tidymodels.org/reference/deliveries.html) ({{reg_info.Deliveries.n:,}}) | One order from a single restaurant, with order time, delivery distance and counts of menu items. | Minutes from placing the order to receiving the food. |
| [Saratoga houses](https://search.r-project.org/CRAN/refmans/mosaicData/html/SaratogaHouses.html) ({{reg_info.SaratogaHouses.n:,}}) | One home in Saratoga County, New York, with lot size, living area, age and number of bathrooms. | The natural log of the house price in dollars. |
| [Chicago ridership](https://modeldata.tidymodels.org/reference/Chicago.html) ({{reg_info.ChicagoRidership.n:,}}) | One day in Chicago, with weather, sports schedules and station entry counts from 14 days earlier. | Thousands of riders entering the Clark/Lake station that day. |

**Why use wine twice?** Suppose the tasters gave a wine a 7. Predicting 6 and predicting 3 both miss the exact label. For regression, the first prediction is one point off and the second is four points off. The same wines let us see whether routing helps with either goal.

<!-- page -->

# Can soft routing identify the correct class?

Accuracy is the percentage of correct labels. The area under the ROC curve (AUC) measures how well the model ranks cases by their score for a class. A value of 0.5 is chance ranking and 1 is perfect ranking. For wine and digits we average each class’s one-versus-rest AUC equally.

**Mean held-out AUC.** Bold marks the highest mean in each row.

{{classification_table}}

**Adult income. Can census records identify people earning over $50,000?** Adaptive routing classified {{clf.Adult.adaptive.Accuracy:.1%}} correctly, compared with {{clf.Adult.hard.Accuracy:.1%}} for the hard tree. Its higher AUC also shows better separation of the two income groups.

**Caravan insurance. Can we rank likely buyers when purchases are rare?** Adaptive AUC reached {{clf.Caravan.adaptive.AUC:.3f}}. Its {{clf.Caravan.adaptive.Accuracy:.1%}} accuracy was close to the {{caravan_majority:.1%}} obtainable by predicting “no purchase” for everyone. AUC captures how well the model prioritizes buyers.

**Telecom churn. Can account records identify customers who leave?** Adaptive routing raised accuracy from {{clf.Churn.hard.Accuracy:.1%}} to {{clf.Churn.adaptive.Accuracy:.1%}} and ranked churners more successfully in these simulated customer records.

**Cell images. Can image features distinguish well-segmented cells from poorly segmented ones?** Fixed flips lowered AUC from {{clf.Cells.hard.AUC:.3f}} to {{clf.Cells.fixed.AUC:.3f}}. Allowing the amount of mixing to vary by split raised it to {{clf.Cells.adaptive.AUC:.3f}}.

**White wine. Can chemistry identify the exact quality rating?** The adaptive tree ranked ratings better, yet exact-match accuracy went from {{clf.WineQuality-7cls.hard.Accuracy:.1%}} to {{clf.WineQuality-7cls.adaptive.Accuracy:.1%}}. The hard tree therefore best answered the exact-rating question.

**Handwritten digits. Can pixel values identify the digit?** Adaptive routing increased correct labels from {{clf.Digits-10cls.hard.Accuracy:.1%}} to {{clf.Digits-10cls.adaptive.Accuracy:.1%}}. Its AUC of {{clf.Digits-10cls.adaptive.AUC:.3f}} means that images of a given digit usually received higher scores for that digit than other images did.

**Interpretation.** Fixed flips improved AUC on {{fixed_auc_wins}} tasks and lowered accuracy on {{fixed_acc_losses}}. Adaptive routing improved both measures over the hard tree on {{both_wins}}. Wine shows why the preferred method can depend on whether the goal is ranking or assigning a label.

<!-- page -->

# Can soft routing reduce prediction error?

Mean squared error (MSE) gives extra weight to large misses. Mean absolute error (MAE) gives the average size of a miss in the target’s units. Lower is better for both. The outcomes have different units, so compare methods within each row.

**Mean held-out MSE.** Bold marks the lowest mean in each row. House prices use natural logs and Chicago ridership uses thousands of riders.

{{regression_table}}

**White wine. How close can a prediction get to the panel’s score?** Adaptive routing reduced MSE, yet its average absolute miss rose from {{reg.WineQuality-reg.hard.MAE:.2f}} to {{reg.WineQuality-reg.adaptive.MAE:.2f}} rating points. Penalizing large misses more heavily changes which method looks best.

**Ames housing. How well do property features predict sale price?** Adaptive routing reduced log-price MSE by {{ames_reduction:.0%}} relative to the hard tree. It also had the lowest absolute error on the log-price scale.

**Communities and Crime. How closely can community features predict the violent-crime rate?** Adaptive routing reduced the average absolute miss from {{reg.CommunitiesCrime.hard.MAE:,.0f}} to {{reg.CommunitiesCrime.adaptive.MAE:,.0f}} violent crimes per 100,000 residents.

**Food deliveries. How closely can order details predict delivery time?** With adaptive routing, the average miss fell from {{reg.Deliveries.hard.MAE:.2f}} to {{reg.Deliveries.adaptive.MAE:.2f}} minutes, about {{delivery_seconds:.0f}} seconds closer to the recorded time per order.

**Saratoga houses. Which routing rule best estimates log sale price?** Fixed soft routing had the lowest MSE, {{reg.SaratogaHouses.fixed.MSE:.4f}}, narrowly ahead of the adaptive tree at {{reg.SaratogaHouses.adaptive.MSE:.4f}}. A constant flip probability worked well for these sales.

**Chicago ridership. How well can we estimate ridership on a held-out day?** With fixed flips, MSE was {{chicago_ratio:.1f}} times the hard-tree value. Tuning brought it back near that baseline. Random folds mix dates, so performance on future days remains an open question.

**Interpretation.** Fixed soft routing reduced MSE on {{fixed_mse_wins}} tasks. Adaptive routing reduced it on {{mse_wins}} relative to the hard tree. Wine and Chicago still favored the hard tree on average absolute error.

<!-- page -->

# How stable are the gains?

## How much smoothing helped?

At the fixed flip rate of 0.10, mean classification AUC was {{one_path:.3f}} with one random path, {{hundred_paths:.3f}} with 100 paths and {{exact_paths:.3f}} when all paths were weighted exactly. In Chicago, inner validation chose a flip rate of {{chicago_alpha}} in {{chicago_count}} of ten folds.

For the adaptive tree, increasing the small-node weight $\lambda$ from 0 to 16 at $\tau = 0.02$ changed the average AUC gain over the hard tree from {{lambda_zero:+.3f}} to {{lambda_sixteen:+.3f}}. Across the classification datasets, the average probability of leaving the hard branch was {{small_nodes:.1%}} at nodes with at most 20 training cases and {{large_nodes:.1%}} at nodes with at least 200.

**Interpretation.** Averaging more paths reduced simulation noise. The flip rate determined how much information was mixed across branches. The adaptive rule concentrated more of that mixing at sparsely supported splits.

## Which differences held up across folds?

We paired methods on the same ten test folds and used the Nadeau–Bengio corrected resampled *t* test to account for overlap in training data. Each Holm correction covered six datasets for one metric and one method comparison.

**Datasets with a significant gain after correction (out of six).**

{{evidence_table}}

**Interpretation.** Against the hard tree, the clearest classification benefit was ranking. In regression, Chicago’s mean MSE favored adaptive routing, but the corrected test left the difference uncertain (Holm-adjusted $p = {{chicago_p:.3f}}$). Across datasets, paired Wilcoxon tests gave $p = {{auc_p:.3f}}$ for adaptive versus hard AUC and $p = {{mse_p:.3f}}$ for MSE. Each test had six dataset pairs, and those *p* values are unadjusted.

## Where do these conclusions apply?

We tested fully grown trees. Adaptive routing searched 32 parameter pairs, compared with eight flip rates for the tuned soft tree, and exact weighting took longer at prediction time. Wine also had {{wine_duplicates:,.0f}} repeated predictor profiles beyond their first occurrence ({{wine_duplicate_share:.0%}} of rows), so random folds can contain identical profiles on both sides.

**Interpretation.** Adaptive routing was most consistently useful when the goal was ranking cases or limiting large numeric errors. For exact wine ratings, typical ridership errors and Saratoga house prices, a simpler rule gave the better mean on the relevant metric.

*Analysis sources.* Nadeau & Bengio (2003), *Inference for the Generalization Error*. Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*. Wilcoxon (1945), *Individual Comparisons by Ranking Methods*. Dataset sources, fold-level results and the full sensitivity grids accompany the report in the project.

<!-- page -->

```{=typst}
#show table: set text(size: 9pt)
#set table(inset: (x: 5pt, y: 2.4pt))
```

# Appendix: Predictive performance of the methods

Mean over the ten held-out folds (five folds, repeated twice). Method names: Original DT = hard tree, Soft DT = fixed soft tree ($\alpha = 0.10$, $n = 100$), Soft DT (tuned α) = tuned soft tree, Improved Soft DT = adaptive tree. The adaptive tree has no $\alpha$ or $n$ because its leaf weights are computed exactly; its most frequently selected ($\tau$, $\lambda$) is shown. For the tuned tree, Alpha is the value chosen most often by inner cross-validation. All metrics, including MAE and R² for regression, are in `results/RESULTS_TABLE_required_format.csv`.

**Classification (Tasks 1 and 3).**

{{required_clf_table}}

<!-- page -->

**Regression (Task 2).** House prices use natural logs; Chicago ridership uses thousands of riders.

{{required_reg_table}}
