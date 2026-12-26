# Orange's widgets on cloud data

A cloud table (the output of Cloud File or Cloud Upload) is an Orange table with the cloud table's columns and **one placeholder row in which every value is missing**. The data itself stays on the cloud machine. Orange's own widgets therefore see no values:

- Widgets that **change the data** (choose columns, filter rows, compute new columns) record their steps, and the machine replays them on all rows when a Cloud widget needs the data.
- Widgets that **look at or compute from the data** see only the empty row. Use the Cloud widget for the job instead, which computes on all rows on the machine.
- Widgets whose output is plain local data (a sample, merged or reshaped rows) give tables that the Cloud widgets refuse with "This is local data, not a cloud table." They were made from the empty row, so Cloud Upload refuses them too.
- The **status bar** of every widget shows how many rows the cloud table has, or "?" while the number isn't known, as after Select Rows. A "1" there usually means local data made from the empty row.
- **Any widget works on all rows after Cloud Download**, also those of other add-ons, if the table fits in your computer's memory: it gives an ordinary table. Choose the rows and columns that you need before it. Cloud Upload takes the result back to the machine.
- Widgets that take a **model** work with the models that Cloud Learner downloads ("Model (local)"), with the exceptions below.
- Widgets that compute **distributions or contingencies** of a cloud table (counts of values, also per class) stop with an error, which Orange shows in its error report: "Orange's widgets can't compute statistics of a cloud table on this computer: …". It names the Cloud widget to use. Rank, Discretize and Purge Domain stop this way in their most common settings, and so do Mosaic Display, Sieve Diagram and Correspondence Analysis. Widgets that read the empty row's values directly can't be stopped; their entries below say what they do. Rank, Discretize, Purge Domain and Create Class have Cloud widgets with the same options that compute on all rows: Cloud Rank, Cloud Discretize, Cloud Purge Domain and Cloud Create Class. For Edit Domain's "Merge infrequent" and "As categorical", use Cloud Categories.

This page covers every widget that Orange 3.41 has. It was checked on a 3,000-row cloud table (the errors above also with Orange 3.39), by comparing each replayed result with the same widget's output on the full table. `tests/test_supported_widgets.py` repeats the checks (`pytest -m slow` for all of them) and fails when Orange has a widget that isn't listed here.

## Steps replayed on all rows

- **Select Columns**: as in Orange.
- **Select Rows**: as in Orange. Matching and Unmatched Data both replay. Annotated Data is local data.
- **Formula** (Feature Constructor in older versions): as in Orange. Give categorical features their list of values; without one, the machine refuses the step.
- **Edit Domain**: renaming columns, renaming and merging categories by hand, and turning categorical columns into numeric or text columns replay. Its "Merge infrequent" and "As categorical" need the values of all rows: use Cloud Categories for them.
  - **Merge infrequent** merges nothing on a cloud table, in each of its modes (fewer than N, less than p %, all but the N most frequent): it counts values on the empty row, which has none. The output is the unchanged table, without a message. Cloud Categories has the same modes and counts on all rows.
  - **As categorical** for numeric, text and time columns takes its categories from the empty row and is refused. Cloud Categories makes numeric and text columns categorical with the values of all rows, in the order Edit Domain gives them (time columns aren't supported).
  - Most other type changes, such as text to numeric, are refused as not supported.
- **Continuize**: one-hot and other codings of categorical columns replay. Normalizing numeric columns learns from the data and is refused: use Cloud Preprocess.
- **Color**: as in Orange.
- **Apply Domain**: as in Orange, with a cloud table as the template: it makes the template's columns for all rows of the data, with the means, cut points, components, ... that were learned from the template by Cloud Preprocess, Cloud Discretize, Cloud Impute, Cloud PCA, Cloud Categories, Cloud Create Class, Cloud Split or a projection's coordinates. The template and the data must be on the same machine.
  - Columns that say something about the template's own rows only are missing for all rows of other data: "Selected", clusters (Cloud k-Means, Cloud DBSCAN, Cloud Louvain Clustering, Cloud Hierarchical Clustering), silhouettes, Cloud Outliers, Cloud Self-Organizing Map, Cloud Manifold Learning, Cloud MDS, Cloud t-SNE, Cloud Aggregate Columns, and the columns of Cloud Group By, Cloud Pivot Table, Cloud Melt and Cloud Transpose. In Orange that is the same for most of them; its k-Means, Outliers, Self-Organizing Map and t-SNE place other rows too.
  - A template on your computer works if its new columns come from steps that replay, for example from Formula. If they were learned from data (Orange's Preprocess, Discretize, ...), the machine refuses them: send the template with Cloud Upload first.
  - A model that was trained on preprocessed data needs no Apply Domain: it prepares the data itself, also in Cloud Predictions.

## Refused: use Cloud Preprocess

These steps learn their settings (means, cut points, components) from the data. Build the recipe in Orange's Preprocess widget and connect its Preprocessor output to Cloud Preprocess, which fits it on all rows.

- **Preprocess**: build the recipe without data connected to Preprocess, and connect its Preprocessor output to Cloud Preprocess. With a cloud table connected, its Preprocessed Data is refused, and a step that counts values (Discretize, Impute, Select Relevant Features with a counting score) stops Preprocess with the error above. It then doesn't send the changed recipe either, so Cloud Preprocess would keep the previous one. The add-on can't change this: Orange's Preprocess sends its recipe only after applying it to its data, and letting that through would let Rank, Discretize and Purge Domain choose columns from the empty row without an error.

## Show nothing on cloud data: use a Cloud widget

- **Data Table**: shows the empty placeholder row. Use Cloud Data Table, which selects rows as Orange's does.
- **Data Info**: shows the real row count in the name, but "1 row" as the size. Use Cloud Data Info, which counts all rows, and also shows the table's memory, its source and the steps that led to it.
- **Column Statistics** (Feature Statistics in older versions): all values missing. Use Cloud Feature Statistics.
- **Distributions**: "does not have any defined values". Use Cloud Distributions, whose selected bars give Selected Data and Data as in Orange.
- **Box Plot**: empty. Use Cloud Box Plot, whose selected boxes give Selected Data and Data as in Orange.
- **Violin Plot**: "Plotting requires at least two instances." Use Cloud Violin Plot, whose selected ranges give Selected Data and Data as in Orange.
- **Line Plot**: an empty plot, without a message. Use Cloud Line Plot, which computes means, ranges and error bars from all rows and draws a line for each row of a table with at most 20,000. A line that you draw selects the rows that Orange's selects.
- **Bar Plot**: an empty plot, without a message. Use Cloud Bar Plot for a table with at most 20,000 rows, for example Cloud Group By's result.
- **Scatter Plot**: "missing for all data points". Use Cloud Scatter Plot, which selects points or rectangles, in groups, as in Orange.
- **Logistic Regression, Tree, Random Forest, kNN, Naive Bayes, SVM, Gradient Boosting, Neural Network, Constant, AdaBoost, Calibrated Learner, Stacking, Stochastic Gradient Descent, Linear Regression, PLS, Scoring Sheet, CN2 Rule Induction**: with cloud data as input they show "Data contains a single target value." (Scoring Sheet: "Fitting failed."). Don't connect the data: connect their Learner output to Cloud Learner or Cloud Test & Score.
- **Curve Fit**: connect the cloud table to it as well, because it needs the columns for its expression, and its Learner output to Cloud Learner or Cloud Test & Score. It shows "Data contains a single target value.", but its Learner works.
- **Test and Score**: "Target variable has no values." Use Cloud Test & Score.
- **Predictions**: predicts the empty row. Use Cloud Predictions.
- **k-Means**: "Too few (1) unique data instances". Use Cloud k-Means.
- **t-SNE**: "Input data needs at least 2 rows". Use Cloud t-SNE, and view its output with Cloud Scatter Plot.
- **Distances**: gives the 1 × 1 matrix of the empty row, without a message. Use Cloud Distances: its matrix stays on the machine for the Cloud widgets that take distances, and Cloud Distance Matrix and Cloud Distance Map show it; Orange's own widgets can't take it.
- **Hierarchical Clustering**: with the matrix of Orange's Distances on cloud data: "Distance matrix is empty." Use Cloud Hierarchical Clustering on Cloud Distances' output.
- **MDS**: "Input data needs at least 2 rows". Use Cloud MDS on the cloud table or on Cloud Distances' output, and view its output with Cloud Scatter Plot.

## Use the Cloud widgets' outputs

These work as usual on Cloud Test & Score's Evaluation Results, computed on all rows:

- **Confusion Matrix**: as in Orange. Its Selected Data and Data outputs hold only the target column.
- **ROC Analysis, Performance Curve, Calibration Plot**: as in Orange (Performance Curve is Lift Curve in older versions).

These work on the model that Cloud Learner downloads with "Download model" ("Model (local)"):

- **Tree Viewer, Pythagorean Tree**: as in Orange, for the models of Orange's Tree. Such a model contains its training rows, so the download grows with the data, and the rows of a selected node go on as local data.
- **Pythagorean Forest**: as in Orange for a Random Forest with a categorical target. The model doesn't contain the training rows, so for a tree that you select there, Pythagorean Tree and Tree Viewer have no rows of the selected nodes: their Selected Data is empty or has only missing values. Leave Tree Viewer's "Node labels" at "None": another choice stops it with an error, and it doesn't choose names for the leaves by itself. With a numeric target, the forest is drawn as in Orange, but Orange computes the "Node color" by mean or standard deviation from the training rows, so these two stop with an error, and so do Pythagorean Tree and Tree Viewer for one of its trees. Use the model of Orange's Tree there, which contains its rows.
- **Nomogram**: as in Orange for Naive Bayes and Logistic Regression. The axes and the markers of Logistic Regression come from all training rows: the machine sends the few numbers that they need with the model. A Logistic Regression that was saved to a file and loaded again shows an error, also when Orange trained it.
- **Scoring Sheet Viewer**: as in Orange.
- **CN2 Rule Viewer**: as in Orange, but for the rows of a selected rule, which the model doesn't contain. Don't connect the cloud table to its Data input either: it takes them from the empty row. Put the rule's conditions in Select Rows instead.
- **Save Model**: saves the model to a file on your computer.

## Load or make data on your computer

These have no input for a cloud table, or make their own data. What they give is on your computer: the Cloud widgets refuse it, and Cloud Upload makes a cloud table of it.

- **File, CSV File Import**: use Cloud File, which loads the file on the machine.
- **Datasets, SQL Table, Paint Data**: connect Cloud Upload, which sends the table to the machine. From SQL Table, at most 1,000,000 rows, as in Orange: export a larger one to a file and load it with Cloud File. With a cloud table connected, Paint Data starts from the empty row.
- **Distance File**: gives a local distance matrix, which the Cloud widgets can't take. Use Cloud Distance File, which loads the same files on the machine.
- **Load Model**: gives a local model. Cloud Predictions takes it, sends it to the machine and predicts all rows of a cloud table with it.

## Learners on large tables

All of Orange's 18 learner widgets work with Cloud Learner and Cloud Test & Score, with the scores that Orange gives on the same rows (their tests compare them on a small table). Learners that use random numbers and have no seed set give slightly different ones each time, as in Orange. Most take seconds for 1,000,000 rows. These take longer. The times are for training once with the default settings, on a table with 12 columns and a machine with 8 cores. Those of CN2 Rule Induction, of SVM, of Scoring Sheet with 1,000,000 rows and the memory of AdaBoost there are estimates from smaller tables:

| Learner | 100,000 rows | 1,000,000 rows | What to do |
|---|---|---|---|
| CN2 Rule Induction | one to two hours | days | "Laplace accuracy" as the evaluation measure, or a "Minimum rule coverage" of 20, makes it about five times faster. Unordered rules are 2 to 20 times slower, and weighted covering at least 10 times. Train it on a sample from Cloud Data Sampler (10,000 rows: a minute or two), or use Tree: 5 seconds for 100,000 rows |
| Scoring Sheet | one to two minutes | about ten times as long | Cross-validate it on a sample |
| AdaBoost with trees of limited depth | 16 seconds | 3.5 minutes | It uses one core. Random Forest uses all of them |
| AdaBoost with a numeric target and trees of unlimited depth (its default) | one minute, a model of 400 MB | not enough memory on small machines (about 4 GB for the model) | Connect a Tree with a limited depth |
| Stacking | the sum of its learners, six times each, side by side | with Logistic Regression, Random Forest and Naive Bayes: one minute | |
| SVM | about four minutes | hours | Logistic Regression or Stochastic Gradient Descent, or a sample |

CN2 Rule Induction is the only one that the machine tries first: Cloud Learner and Cloud Test & Score say how long it takes if that is more than a minute, and start it only when you press Start if it is more than two hours. Stop ends the training of any learner at once.

## Not supported

- **Rank**: use Cloud Rank, which scores on all rows. With Information Gain, Gain Ratio, Gini or FCBF checked (Gain Ratio and Gini are its defaults for a categorical target), Rank stops with the error above. It then stays busy until its data or its scoring methods change. The add-on can't end that: Orange's Rank passes errors from its scoring on to Orange's error report without finishing, and it turns a `ValueError` into empty scores, after which it would choose arbitrary columns without a message. ANOVA, χ², ReliefF, and for a numeric target Univariate Regression and RReliefF (its defaults), and learners on its Scorer input can't be stopped: they give no scores on the empty row, so Best Ranked picks arbitrary columns.
- **Discretize**: use Cloud Discretize, which has Discretize's methods and settings per column and finds the cut points on all rows (or Discretize in Cloud Preprocess). With Equal frequency or Entropy vs. MDL, Discretize stops with the error above. Custom cut points are refused by the machine, with a message that names Cloud Discretize. Equal width, Natural binning and Fixed width can't be stopped: the empty row has nothing to cut, so they drop the numeric columns.
- **Purge Domain**: use Cloud Purge Domain, which has Purge Domain's options and decides on all rows. On a table with numeric columns, its default "Remove constant features" stops with the error above. "Remove unused values" without it is refused by the machine, because the empty row uses none of the values; the message names Cloud Purge Domain. On a table without numeric columns it can't be stopped: it removes every categorical column.
- **Mosaic Display**: stops with the error above. Use Cloud Mosaic Display, which counts all rows and scores the mosaics for "Find Informative Mosaics" on the machine. The selected cells give Selected Data and Data as in Orange.
- **Sieve Diagram**: stops with the error above. Use Cloud Sieve Diagram, which counts all rows and scores the pairs for "Score Combinations" on the machine. The selected cells give Selected Data and Data as in Orange.
- **Heat Map**: draws nothing, because the empty row has no values. Use Cloud Heat Map, which has Heat Map's options. A table with more than 20,000 rows is always merged by k-means, from all rows. The selected rows, or those of the selected clusters, give Selected Data and Data as in Orange.
- **PCA**: shows an error report. Use Cloud PCA, which has PCA's options and finds the components of all rows, always exactly. Its outputs are those of PCA, as cloud tables.
- **Create Class**: refused by the machine. It counts matches on the empty row, so on a cloud table it keeps only its first rule. Use Cloud Create Class, which has Create Class's options and keeps its rules as Create Class does on all rows.
- **Aggregate Columns**: gives local data. Use Cloud Aggregate Columns, which has Aggregate Columns' options, or Formula, e.g. `x1 + x2`.
- **Concatenate**: puts the empty rows of its inputs together, as local data. Use Cloud Concatenate, which has Concatenate's options.
- **Data Sampler**: gives samples of the empty row, as local data. Use Cloud Data Sampler, which has Data Sampler's options and draws the same rows with "Replicable" on.
- **Randomize**: gives the empty row as local data. Use Cloud Randomize, which has Randomize's options.
- **Unique**: gives the empty row as local data. Use Cloud Unique, which has Unique's options and keeps the same rows.
- **Merge Data**: merges the empty rows of its inputs, as local data. Use Cloud Merge Data, which has Merge Data's options and matches all rows.
- **Select by Data Index**: compares the empty rows of its inputs and gives local data. Use Cloud Select by Data Index.
- **Group by**: aggregates the empty row and gives local data. Use Cloud Group By, which has Group by's options and aggregates all rows.
- **Pivot Table**: shows and gives nothing, because all values are missing in the empty row. Use Cloud Pivot Table, which has Pivot Table's options and selects cells as Orange's does.
- **Impute**: learns from the empty row and gives it as local data, or "Imputation failed". Use Cloud Impute, which has Impute's methods, for all columns and for single ones, and learns from all rows.
- **Melt**: melts the empty row and gives local data without rows. Use Cloud Melt, which has Melt's options and melts all rows.
- **Transpose**: turns the empty row into the only column of a local table. Use Cloud Transpose, which has Transpose's options and turns all rows, up to 20,000 of them.
- **Create Instance**: has no values to start from, because all are missing in the empty row, and gives local data. Use Cloud Create Instance, which starts from the median or most frequent value of all rows and adds the row to the cloud table.
- **Split**: for a text column, gives the unchanged table without a message: it takes the new columns from the empty row, which has no text. For a categorical column, its step is refused. Use Cloud Split, which has Split's options and finds the values on all rows.
- **Python Script**: runs on your computer, and its `in_data` is the empty row, so a script that reads values gets only missing ones. Use Formula for new columns, or put Cloud Download before it: the script then gets all rows as an ordinary table, which has to fit in your computer's memory. Cloud Upload sends its result to the machine.
- **Correlations**: shows "At least two instances are needed", because it sees one empty row. Use Cloud Correlations, which has Correlations' options and compares the columns on all rows. Its Features output chooses the columns of Cloud Scatter Plot.
- **Outliers**: computes on the empty row and shows an error. Use Cloud Outliers, which has Outliers' methods and options, learns from all rows, and gives Outliers, Inliers and Data as in Orange.
- **Neighbors**: computes on the empty row and shows an error. Use Cloud Neighbors, which has Neighbors' options and compares all rows with the rows of a second cloud table, such as a selection. Its output is that of Neighbors, as a cloud table.
- **Save Data**: saves only the empty placeholder row. Use Cloud Save Data, which writes all rows on the machine as `.tab`, CSV or Parquet, to your cloud's storage or your computer. For Orange's other formats (Excel, Pickle), put Cloud Download before Save Data.
- **Linear Projection**: shows "At least two data instances are required", because it sees one empty row. Use Cloud Linear Projection, which finds the placements and scores the combinations for "Suggest Features" on all rows. The selected rows give Selected Data and Data as in Orange.
- **Radviz**: shows the same error. Use Cloud Radviz, which does the same for Radviz.
- **FreeViz**: shows the same error. Use Cloud FreeViz, which optimizes on all rows, also of a table with more than the 10,000 that FreeViz takes.
- **Silhouette Plot**: shows "Need at least two non-empty clusters", because it sees one empty row. Use Cloud Silhouette Plot, which computes the silhouettes of all rows, also from Cloud Distances' output, and gives Selected Data and Data as in Orange.
- **Venn Diagram**: shows nothing or an error. Use Cloud Venn Diagram, which compares all rows of up to five cloud tables, and gives Selected Data and Data as in Orange.
- **DBSCAN**: shows "Not enough unique data instances", because it sees one empty row. Use Cloud DBSCAN, which compares all rows, plots the distances of all of them, and gives Data with the clusters and core rows as in Orange.
- **Louvain Clustering**: stops with an error, because it sees one empty row. Use Cloud Louvain Clustering, which finds the same clusters among all rows. It has no Network output.
- **Manifold Learning**: computes on the empty row and shows an error. Use Cloud Manifold Learning, which has Manifold Learning's methods and options and places all rows. Its output is that of Manifold Learning, as a cloud table, for Cloud Scatter Plot. Most methods compare all rows with each other, so it says first if the machine's memory isn't enough.
- **Self-Organizing Map**: shows "SOM needs at least two data rows without missing values", because it sees one empty row. Use Cloud Self-Organizing Map, which has its options and trains the map with all rows. The selected cells give Selected Data and Data as in Orange.
- **Correspondence Analysis**: stops with the error above. Use Cloud Correspondence Analysis, which has its options and counts all rows. Its Coordinates output is that of Correspondence Analysis, a small local table.
- **Distance Matrix**: can't take Cloud Distances' output, and Orange's Distances gives it only the 1 × 1 matrix of the empty row. Use Cloud Distance Matrix, which shows the matrix on the machine a page at a time, and sends the selected items on as a smaller matrix.
- **Distance Map**: the same. Use Cloud Distance Map, which draws all distances (averages of blocks when there are more than 1,000 rows), sorted by clustering as in Orange, and gives Selected Data and Data as in Orange.
- **Distance Transformation**: the same. Use Cloud Distance Transformation, which has its options and makes a second matrix on the machine.
- **Save Distance Matrix**: the same. Use Cloud Save Distance Matrix, which writes the same files on the machine and saves them in your cloud's storage or on your computer. The other widgets that take Cloud Distances' output are Cloud Hierarchical Clustering, Cloud MDS and Cloud Silhouette Plot.
- **Feature as Predictor**: use Cloud Feature as Predictor, which has its options, looks at all rows and gives the learner and the model, also for Cloud Predictions. With a numeric target, or a categorical column that has the target's values, Orange's widget works too: its Learner output in Cloud Learner and Cloud Test & Score, and its Model output in Cloud Predictions. For a numeric column with a categorical target (a column of probabilities, for example), and with its "Transform through … function" option, it computes on the empty row and stops with an error.
- **Parameter Fitter**: shows "At least 7 instances are needed", because it sees one empty row. Use Cloud Parameter Fitter, which has its options and scores all values on all rows, side by side.
- **Permutation Plot**: shows "At least 7 instances are needed", because it sees one empty row. Use Cloud Permutation Plot, which has its options and scores all permutations on all rows, side by side.
