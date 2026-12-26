# Orange's widgets on cloud data

Every widget of Orange 3.41 is on this page, with what it does on a cloud table and what to use. There are four cases:

| | Orange's widgets | What to do |
|---|---|---|
| [Work as in Orange](#work-as-in-orange) | Select Columns, Select Rows, Formula, Edit Domain, Continuize, Color, Apply Domain | Connect the cloud table to them |
| [Take what the Cloud widgets send](#take-what-the-cloud-widgets-send) | all learners, the model viewers, ROC Analysis, Confusion Matrix, ... | Connect them to Cloud Learner, Cloud Test & Score or Cloud Predictions |
| [Have a Cloud widget](#have-a-cloud-widget) | Data Table, Group by, Box Plot, PCA, k-Means, ... | Use the Cloud widget with the same name |
| [Work on your computer](#work-on-your-computer) | Datasets, Paint Data, Python Script, ... | Bring the data to or from the machine with Cloud Upload or Cloud Download |

Widgets of **other add-ons** work after Cloud Download, if the table fits in your computer's memory. Cloud Upload takes their result back to the machine.

## Why Orange's widgets need help

A cloud table (the output of Cloud File or Cloud Upload) is an Orange table with the cloud table's columns and **one placeholder row in which every value is missing**. The data itself stays on the cloud machine. Orange's own widgets therefore see no values:

- Widgets that **change the data** (choose columns, filter rows, compute new columns) record their steps, and the machine replays them on all rows when a Cloud widget needs the data.
- Widgets that **look at or compute from the data** see only the empty row. The Cloud widget with the same name computes on all rows on the machine.
- Some widgets give **plain local data** made from the empty row. The Cloud widgets refuse it with "This is local data, not a cloud table.", and Cloud Upload refuses it too.
- Widgets that **count values** (Rank, Discretize, Mosaic Display, ...) stop with an error, which Orange shows in its error report: "Orange's widgets can't compute statistics of a cloud table on this computer: …". It names the Cloud widget to use. Below, this is "the error about statistics".
- The **status bar** of every widget shows how many rows the cloud table has. After Select Rows it shows "?", because only the machine can count them. A Cloud widget that computes on the table shows the number when it is done. A "1" usually means local data made from the empty row.

The page was checked on a 3,000-row cloud table, by comparing each replayed result with the same widget's output on the full table. `tests/test_supported_widgets.py` repeats the checks (`pytest -m slow` for all of them) and fails when Orange has a widget that isn't listed here.

## Work as in Orange

The machine replays the steps of these widgets on all rows.

- **Select Columns**: as in Orange.
- **Select Rows**: as in Orange. Matching and Unmatched Data both replay. Annotated Data is local data.
- **Formula** (Feature Constructor in older versions): as in Orange. Give categorical features their list of values; without one, the machine refuses the step.
- **Edit Domain**: renaming columns, renaming and merging categories by hand, and turning categorical columns into numeric or text columns replay. Use Cloud Categories for what needs the values of all rows:
  - **Merge infrequent** merges nothing on a cloud table, and gives no message, because it counts values on the empty row. Cloud Categories has the same modes.
  - **As categorical** is refused. Cloud Categories does it for numeric and text columns, with the categories in the same order. It doesn't take time columns.
  - Most other type changes, such as text to numeric, are refused: set the type in Cloud File instead.
- **Continuize**: one-hot and other codings of categorical columns replay. Normalizing numeric columns learns from the data and is refused: use Cloud Preprocess.
- **Color**: as in Orange.
- **Apply Domain**: as in Orange, with a cloud table as the template. It makes the template's columns for all rows of the data, with the means, cut points, components, ... that were learned from the template by Cloud Preprocess, Cloud Discretize, Cloud Impute, Cloud PCA, Cloud Categories, Cloud Create Class, Cloud Split or a projection's coordinates. The template and the data must be on the same machine.
  - Columns that say something about the template's own rows only are missing for all rows of other data: "Selected", clusters (Cloud k-Means, Cloud DBSCAN, Cloud Louvain Clustering, Cloud Hierarchical Clustering), silhouettes, Cloud Outliers, Cloud Self-Organizing Map, Cloud Manifold Learning, Cloud MDS, Cloud t-SNE, Cloud Aggregate Columns, and the columns of Cloud Group By, Cloud Pivot Table, Cloud Melt and Cloud Transpose. In Orange that is the same for most of them; its k-Means, Outliers, Self-Organizing Map and t-SNE place other rows too.
  - A template on your computer works if its new columns come from steps that replay, for example from Formula. If they were learned from data (Orange's Preprocess, Discretize, ...), the machine refuses them: send the template with Cloud Upload first.
  - A model that was trained on preprocessed data needs no Apply Domain: it prepares the data itself, also in Cloud Predictions.

## Take what the Cloud widgets send

### Learners: connect their Learner output

Connect the learner to Cloud Learner, Cloud Test & Score or Cloud Permutation Plot (Random Forest and PLS also to Cloud Parameter Fitter), and the cloud table to that Cloud widget. Don't connect the cloud table to the learner itself: it then shows "Data contains a single target value." (Scoring Sheet: "Fitting failed.").

- **Logistic Regression, Tree, Random Forest, kNN, Naive Bayes, SVM, Gradient Boosting, Neural Network, Constant, AdaBoost, Calibrated Learner, Stacking, Stochastic Gradient Descent, Linear Regression, PLS, Scoring Sheet, CN2 Rule Induction**: give the scores that Orange gives on the same rows. Learners that use random numbers and have no seed set give slightly different ones each time, as in Orange. Some take long on large tables: see [Learners on large tables](#learners-on-large-tables).
- **Curve Fit**: the same, but connect the cloud table to it as well, because it needs the columns for its expression. It shows "Data contains a single target value.", but its Learner works.

### Evaluation results and models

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

## Have a Cloud widget

Each of these Cloud widgets has the options of Orange's widget and computes on all rows. The rows that it sends on are a cloud table. It is in the section of the toolbox with the same name: Cloud Rank is in Cloud: Data, as Rank is in Data. The widget's help page (F1) says where it differs from Orange's.

### Data

- **Data Table**: shows the empty row. Use Cloud Data Table, which selects rows as Orange's does.
- **Data Info**: shows the real row count in the name, but "1 row" as the size. Use Cloud Data Info, which also shows the table's memory, its source and the steps that led to it.
- **Rank**: use Cloud Rank. With its usual scores, Orange's widget stops with the error about statistics, and stays busy until its data or its scores change. With ANOVA, χ², ReliefF, Univariate Regression, RReliefF or a learner on its Scorer input, it gives no scores, and Best Ranked picks arbitrary columns.
- **Column Statistics** (Feature Statistics in older versions): all values missing. Use Cloud Feature Statistics.
- **Save Data**: saves only the empty row. Use Cloud Save Data, which writes all rows on the machine as `.tab`, CSV or Parquet, to your cloud's storage or your computer. For Orange's other formats (Excel, Pickle), put Cloud Download before Save Data.

### Transform

- **Data Sampler**: gives samples of the empty row. Use Cloud Data Sampler, which draws the rows that Orange's draws with "Replicable" on.
- **Transpose**: turns the empty row into the only column of a local table. Use Cloud Transpose, for tables with up to 20,000 rows.
- **Split**: for a text column, gives the unchanged table without a message. For a categorical column, its step is refused. Use Cloud Split, which finds the values on all rows.
- **Merge Data**: merges the empty rows of its inputs. Use Cloud Merge Data.
- **Concatenate**: puts the empty rows of its inputs together. Use Cloud Concatenate.
- **Select by Data Index**: compares the empty rows of its inputs. Use Cloud Select by Data Index.
- **Unique**: gives the empty row. Use Cloud Unique, which keeps the rows that Orange's keeps.
- **Aggregate Columns**: gives local data. Use Cloud Aggregate Columns, or Formula, e.g. `x1 + x2`.
- **Group by**: aggregates the empty row. Use Cloud Group By.
- **Pivot Table**: shows and gives nothing. Use Cloud Pivot Table, which selects cells as Orange's does.
- **Preprocess**: use Cloud Preprocess, which takes its recipe from Orange's widget: build it in Preprocess without data connected, and connect its Preprocessor output to Cloud Preprocess. With a cloud table connected to Preprocess, its own Preprocessed Data is refused, and a recipe that counts values (Discretize, Impute, Select Relevant Features with a counting score) stops it with the error about statistics. It then doesn't send the changed recipe, so Cloud Preprocess would keep the previous one.
- **Impute**: learns from the empty row, or shows "Imputation failed". Use Cloud Impute.
- **Discretize**: use Cloud Discretize. With Equal frequency or Entropy vs. MDL, Orange's widget stops with the error about statistics. Custom cut points are refused by the machine. Equal width, Natural binning and Fixed width can't be stopped: they drop the numeric columns, because the empty row has nothing to cut.
- **Randomize**: gives the empty row. Use Cloud Randomize.
- **Purge Domain**: use Cloud Purge Domain. On a table with numeric columns, "Remove constant features" (on by default) stops Orange's widget with the error about statistics, and "Remove unused values" alone is refused by the machine. On a table without numeric columns it can't be stopped: it removes every categorical column.
- **Melt**: gives a table without rows. Use Cloud Melt.
- **Create Class**: refused by the machine, because on the empty row it keeps only its first rule. Use Cloud Create Class.
- **Create Instance**: has no values to start from. Use Cloud Create Instance, which starts from the median or most frequent values of all rows.

### Visualize

What you select in these Cloud widgets goes on as "Selected Data" and "Data", as in Orange.

- **Box Plot**: empty. Use Cloud Box Plot.
- **Violin Plot**: "Plotting requires at least two instances." Use Cloud Violin Plot.
- **Distributions**: "does not have any defined values". Use Cloud Distributions.
- **Scatter Plot**: "missing for all data points". Use Cloud Scatter Plot, which draws up to 20,000 rows as points and more as a density.
- **Line Plot**: an empty plot, without a message. Use Cloud Line Plot, which computes means, ranges and error bars from all rows and draws a line for each row of a table with at most 20,000.
- **Bar Plot**: an empty plot, without a message. Use Cloud Bar Plot for a table with at most 20,000 rows, for example Cloud Group By's result.
- **Sieve Diagram**: stops with the error about statistics. Use Cloud Sieve Diagram, which also scores the pairs of columns on the machine.
- **Mosaic Display**: stops with the error about statistics. Use Cloud Mosaic Display, which also scores the combinations of columns on the machine.
- **FreeViz**: "At least two data instances are required". Use Cloud FreeViz, which also takes tables with more than the 10,000 rows that Orange's takes.
- **Linear Projection**: the same message. Use Cloud Linear Projection.
- **Radviz**: the same message. Use Cloud Radviz.
- **Heat Map**: draws nothing. Use Cloud Heat Map, which merges the rows of a table with more than 20,000 by k-means, from all rows.
- **Venn Diagram**: shows nothing or an error. Use Cloud Venn Diagram, for up to five cloud tables.
- **Silhouette Plot**: "Need at least two non-empty clusters". Use Cloud Silhouette Plot, which also takes Cloud Distances' output.

### Evaluate

- **Test and Score**: "Target variable has no values." Use Cloud Test & Score.
- **Predictions**: predicts the empty row. Use Cloud Predictions, with models from Cloud Learner or from your computer.
- **Feature as Predictor**: use Cloud Feature as Predictor. For a column of probabilities or with "Transform through … function", Orange's widget computes on the empty row and stops with an error. For a numeric target, or a categorical column that has the target's values, its Learner and Model outputs work with the Cloud widgets too.
- **Permutation Plot**: "At least 7 instances are needed". Use Cloud Permutation Plot.
- **Parameter Fitter**: "At least 7 instances are needed". Use Cloud Parameter Fitter.

### Unsupervised

- **Distance File**: gives a local distance matrix, which the Cloud widgets can't take. Use Cloud Distance File, which loads the same files on the machine.
- **Distances**: gives the 1 × 1 matrix of the empty row, without a message. Use Cloud Distances. Its matrix stays on the machine, for the Cloud widgets that take distances. Orange's own widgets can't take it, which is why the next ones have a Cloud widget too.
- **Distance Matrix**: use Cloud Distance Matrix, which shows the matrix a page at a time.
- **Distance Map**: use Cloud Distance Map, which draws averages of blocks when there are more than 1,000 rows.
- **Distance Transformation**: use Cloud Distance Transformation.
- **Save Distance Matrix**: use Cloud Save Distance Matrix, which saves in your cloud's storage or on your computer.
- **Hierarchical Clustering**: "Distance matrix is empty." Use Cloud Hierarchical Clustering on Cloud Distances' output.
- **MDS**: "Input data needs at least 2 rows". Use Cloud MDS on the cloud table or on Cloud Distances' output, and Cloud Scatter Plot to see the result.
- **t-SNE**: "Input data needs at least 2 rows". Use Cloud t-SNE, and Cloud Scatter Plot to see the result.
- **Manifold Learning**: shows an error. Use Cloud Manifold Learning, and Cloud Scatter Plot to see the result.
- **k-Means**: "Too few (1) unique data instances". Use Cloud k-Means.
- **Louvain Clustering**: stops with an error. Use Cloud Louvain Clustering, which finds the same clusters. It has no Network output.
- **DBSCAN**: "Not enough unique data instances". Use Cloud DBSCAN.
- **Self-Organizing Map**: "SOM needs at least two data rows without missing values". Use Cloud Self-Organizing Map.
- **PCA**: shows an error report. Use Cloud PCA, whose components are always exact.
- **Correlations**: "At least two instances are needed". Use Cloud Correlations. Its Features output chooses the columns of Cloud Scatter Plot.
- **Correspondence Analysis**: stops with the error about statistics. Use Cloud Correspondence Analysis.
- **Outliers**: shows an error. Use Cloud Outliers.
- **Neighbors**: shows an error. Use Cloud Neighbors, whose reference is a second cloud table, such as a selection.

## Work on your computer

These have no input for a cloud table, or do their work on your computer on purpose.

- **File, CSV File Import**: read a file into your computer's memory. Use Cloud File, which loads the file on the machine.
- **Datasets, SQL Table, Paint Data**: connect Cloud Upload, which sends the table to the machine. From SQL Table, at most 1,000,000 rows, as in Orange: export a larger one to a file and load it with Cloud File. With a cloud table connected, Paint Data starts from the empty row.
- **Load Model**: gives a local model. Cloud Predictions takes it, sends it to the machine and predicts all rows of a cloud table with it.
- **Python Script**: your script runs on your computer, and the machine doesn't run scripts, so `in_data` is the empty row. Put Cloud Download before it: the script then gets all rows, which have to fit in your computer's memory. Cloud Upload sends its result to the machine. For new columns, use Formula instead: it needs no download.

## Learners on large tables

Most learners take seconds for 1,000,000 rows. These take longer. The times are for training once with the default settings, on a table with 12 columns and a machine with 8 cores. Those of CN2 Rule Induction, of SVM, of Scoring Sheet with 1,000,000 rows and the memory of AdaBoost there are estimates from smaller tables:

| Learner | 100,000 rows | 1,000,000 rows | What to do |
|---|---|---|---|
| CN2 Rule Induction | one to two hours | days | "Laplace accuracy" as the evaluation measure, or a "Minimum rule coverage" of 20, makes it about five times faster. Unordered rules are 2 to 20 times slower, and weighted covering at least 10 times. Train it on a sample from Cloud Data Sampler (10,000 rows: a minute or two), or use Tree: 5 seconds for 100,000 rows |
| Scoring Sheet | one to two minutes | about ten times as long | Cross-validate it on a sample |
| AdaBoost with trees of limited depth | 16 seconds | 3.5 minutes | It uses one core. Random Forest uses all of them |
| AdaBoost with a numeric target and trees of unlimited depth (its default) | one minute, a model of 400 MB | not enough memory on small machines (about 4 GB for the model) | Connect a Tree with a limited depth |
| Stacking | the sum of its learners, six times each, side by side | with Logistic Regression, Random Forest and Naive Bayes: one minute | |
| SVM | about four minutes | hours | Logistic Regression or Stochastic Gradient Descent, or a sample |

CN2 Rule Induction is the only one that the machine tries first: Cloud Learner and Cloud Test & Score say how long it takes if that is more than a minute, and start it only when you press Start if it is more than two hours. Stop ends the training of any learner at once.
