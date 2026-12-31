# Changelog

The changes in each release of orange3-cloud.

## 1.3.0

**An assistant draws workflows for you.** Click the button at the top right of the canvas, or choose **View → Assistant**, describe your data and what you want to find out, and Claude, an AI model by Anthropic, draws the workflow on the canvas. See [The assistant](README.md#the-assistant).

- **It draws new workflows, changes the one that is there, and answers questions about it.** One Undo takes a drawing back. It asks before it removes a widget that you didn't ask to remove.
- **It works with and without the cloud:** with Orange's own widgets for data on your computer, and with the Cloud widgets for data on the machine. It needs no cloud account.
- **It needs your own Anthropic API key,** and Anthropic bills you for each message, usually a few cents for a conversation. The key is kept in your computer's password store. Without a key, the assistant does nothing.
- **It doesn't see your data.** What you write goes to Anthropic, with the list of widgets and what is on the canvas: see [What the assistant sends](README.md#what-the-assistant-sends).
- **The "?" in the panel opens its help:** examples, how to get a key and set a monthly limit, costs, and what to do about problems.
- Installing the add-on now also installs Anthropic's Python library.

The machine image has a newer Debian, with the fix for CVE-2026-146371 in `linux-libc-dev`, header files that come with its C compiler. The Cloud widgets are as in 1.2.1.

## 1.2.1

- **The add-on now needs Orange 3.40 or newer, Python 3.11 or newer, and SciPy 1.16.2 or newer.** With SciPy 1.15.0 to 1.16.1 or NumPy 2.2.0 to 2.2.5, the machine could lose all its tables: the matrix library in them can crash after Cloud k-Means ran at the same time as another job. Installing the add-on updates SciPy and NumPy where needed.
- **The machine keeps using all its cores after two jobs ran at the same time.** After two Cloud k-Means jobs that overlapped, its matrix calculations, such as those of Cloud PCA, ran on one core until it stopped.

## 1.2.0

**Large tables are changed and modelled much faster.** The [taxi demo](docs/demo-taxi.md)'s year of 48.7 million trips takes 11 minutes on a Medium machine instead of 34, and costs about $0.17.

- **Feature Constructor is faster on large cloud tables.** The machine computes the new columns on all its cores instead of one, and only once instead of twice for categorical ones. On the taxi demo's year (48.7 million trips) on a Medium machine, it and Select Rows took 43 seconds instead of five and a half minutes. The values are the same.
- **Logistic Regression trains much faster on large tables**, in Cloud Test & Score, Cloud Learner and the other widgets that train. Orange's solver often needs hundreds or thousands of steps, mostly when columns have different sizes or come from categories. The machine changes the variables first and then needs tens, on all its cores, with any columns and any number of target values. On 3 million rows it took 2 to 11 seconds where Orange's own training took 12 to more than 72. Training with the L1 penalty is as before.
- **Its results differ a little from Orange's** on tables with a million values or more, because it gets closer to the best coefficients, where Orange's training stops before. On the taxi demo's trips, the AUC differed by 0.0001 and probabilities by 0.0004 on average, 0.04 at most. The difference is large where Orange's stops much too early, for example with a column of dates and times: there Orange's model is of little use, and the machine's is better. Smaller tables give the same results as before, and so do other learners.
- **Cloud Test & Score is faster on large tables.** Logistic Regression also needs less than half the memory if there are many categories, so more folds fit side by side, and the scores are computed on all cores, also in Cloud Predictions. On the taxi demo's year on a Medium machine it took 7 minutes instead of 26.
- **Cross-validation uses the machine's memory better.** After it had to stop a part for memory, it kept running fewer at a time to the end. Now it starts more again when there is room for them.
- **Cloud Learner says what to connect** when it has no data or no learner: a cloud table, and a learner from Orange's own Model section.

## 1.1.0

**Every widget of Orange now has its place in a cloud workflow.** There are 46 new Cloud widgets, 66 in all. Where one of Orange's own widgets can't work on a cloud table, there is a Cloud widget with the same name and options, and it computes on all rows on the machine. The others work as they are, or on your computer. [docs/supported-widgets.md](docs/supported-widgets.md) lists all of them. Workflows from earlier versions open as before.

The toolbox has six Cloud sections instead of one, named after Orange's own. Each Cloud widget is where Orange has its version of it: Cloud Melt is in **Cloud: Transform**, as Melt is in **Transform**.

### New widgets

- **To and from the machine:** Cloud Upload sends a table from your computer, for example from Datasets, Paint Data or SQL Table. Cloud Download brings a cloud table to your computer, for Python Script and other add-ons. Cloud Save Data saves all rows as `.tab`, CSV or Parquet, in your cloud's storage or on your computer: the machine writes the file and sends it there itself. Cloud Data Info shows a table's size, missing values, memory and steps.
- **Rows and columns:** Cloud Data Sampler, Cloud Unique, Cloud Concatenate, Cloud Merge Data, Cloud Select by Data Index, Cloud Aggregate Columns, Cloud Split, Cloud Randomize and Cloud Create Instance. With the same settings, they give the rows that Orange's widgets give, samples included.
- **Summaries and new shapes:** Cloud Group By, with 18 ways to aggregate; Cloud Pivot Table, whose selected cells go on as their rows; Cloud Melt and Cloud Transpose.
- **Missing values:** Cloud Impute, with Orange's methods for all columns or for single ones. It learns from all rows and trains several models at once.
- **Plots:** Cloud Violin Plot, Cloud Line Plot, Cloud Bar Plot, Cloud Heat Map, Cloud Mosaic Display, Cloud Sieve Diagram, Cloud Linear Projection, Cloud Radviz, Cloud FreeViz, Cloud Silhouette Plot and Cloud Venn Diagram. Small tables are drawn as in Orange. For large ones you see densities, averages or clusters of all rows, and the widget says so. Rankings such as "Find Informative Mosaics" and "Suggest Features" run on the machine.
- **Structure in the data:** Cloud PCA, Cloud Correlations, Cloud Correspondence Analysis, Cloud Outliers, Cloud Neighbors, Cloud DBSCAN, Cloud Louvain Clustering, Cloud Manifold Learning and Cloud Self-Organizing Map. A million rows take most of them seconds to a few minutes. Methods that compare every row with every other one need more: these widgets check the machine's memory first, and say how long it takes.
- **Distances:** Cloud Distance Matrix, Cloud Distance Map, Cloud Distance Transformation, Cloud Distance File and Cloud Save Distance Matrix work with the matrix of Cloud Distances, which stays on the machine.
- **Models:** Cloud Parameter Fitter tries values of a parameter, Cloud Permutation Plot compares a learner with chance, and Cloud Feature as Predictor uses a column as a model. All values, permutations and folds run in parallel, and the scores show as soon as they are there.

Some results differ from Orange's on purpose, where Orange's widget gives a wrong or approximate one. For example, Cloud PCA's components are always exact, and Cloud Neighbors doesn't put rows without a distance first. Each widget's help page says where.

### Selections, models and learners

- **What you select goes on as a cloud table,** as in Orange, also in Cloud Data Table, Cloud Distributions, Cloud Box Plot and Cloud Scatter Plot: "Selected Data" has the selected rows, and "Data" all rows with a "Selected" column. A selection of millions works like one of ten, and is saved with the workflow. In Cloud Scatter Plot, dragging now selects: choose Pan or Zoom below the options to move the plot, or zoom with the mouse wheel.
- **All of Orange's learner widgets work** with Cloud Learner and Cloud Test & Score, now also CN2 Rule Induction. CN2 is slow, as in Orange: the widget says how long it takes, and above two hours it waits until you press Start.
- **Stop** in Cloud Learner and Cloud Test & Score ends the training at once, with any learner. A training that needs too much memory no longer takes the tables on the machine with it.
- **Cloud Predictions takes models on your computer,** such as one from Load Model, and predicts all rows with them.
- **Pythagorean Forest, Nomogram and CN2 Rule Viewer** show the models that Cloud Learner downloads.
- **Apply Domain** works with a template from Cloud Preprocess, Cloud Discretize, Cloud Impute, Cloud PCA or another Cloud widget: it prepares another cloud table with what was learned from the template's rows.
- **Cloud Scatter Plot** has a Features input: connect Cloud Correlations to see the pair of columns that you select there.

### Better than before

- **The status bar** of every widget shows how many rows a cloud table has, where it showed "1". After Select Rows it shows "?" until the machine has counted the rows. Then the Cloud widgets that compute on the table, such as the plots, show the number.
- **The machine's memory** no longer fills up with the tables that it makes for the steps and selections of a workflow. When work needs their memory, those unused longest go, and are made again when a widget needs them.
- **After a short loss of the connection,** the Cloud widgets go on by themselves with what they were doing.
- **Cloud Test & Score** leaves out rows without a target value, and says how many they are. For a class with fewer rows than folds, it makes the folds of Orange's Test and Score. In both cases, scores could be empty or differ from Orange's before. It also says when a score couldn't be computed. If the test data hasn't all columns that the learners are trained on, it names them.
- **Faster:** the exact silhouettes of Cloud k-Means (up to six times), Stacking, Scoring Sheet and Calibrated Learner, and the histograms of Cloud Feature Statistics for columns with very many values.
- **Cloud File** reads texts with several lines, and times with fractions of a second to the last digit. It loads a file whose name has braces, and a time in a year before 1678 or after 2261 no longer stops the load.
- **Cloud Box Plot** shows the rows whose value is missing, in gray. **Cloud Rank** works on sparse tables. **Cloud Data Table** shows the first 1,000 characters of longer texts, which could keep Orange busy for a minute.
- **A second taxi demo,** [examples/taxi-flat-fare.ows](examples/taxi-flat-fare.ows), uses the new widgets: a line in a plot of a year's trips, and what is behind it. See [docs/demo-taxi.md](docs/demo-taxi.md#a-second-look-what-is-the-line-at-70).

### Fixed

- Requests to a cloud machine no longer fail now and then with "closed the connection", and a Cloud widget that waited for an answer when the connection broke goes on at once, not after up to a minute.
- Steps after a cloud table no longer fail with "ImportError: ('PyQt6', 'PyQt5', …)" once one of Orange's widgets that color their display by a column has been connected to the table.
- On Azure, Start no longer fails now and then with "The machine stopped while starting (stopped)."
- New input for a Cloud widget, or closing it, also stops the machine's work on the steps before it.
- Cloud Distributions, Cloud Box Plot and Cloud Scatter Plot choose columns again for a table that follows one without suitable columns. Cloud Scatter Plot draws cells gray when none of their rows has a value in the color column.
- Cloud Predictions and Cloud Test & Score with many models, or with a target with many classes, no longer use up the machine's memory, which took all tables on the machine with it. If there isn't enough for the predictions, the widget says how much they need and what you can do.
- When you change something in Cloud Predictions, the machine stops predicting at once. Before, a slow model such as a support vector machine went on for a minute or more.
- The colors that you give columns with Orange's Color stay when a Cloud widget changes the table.
- The progress bar no longer goes back when the machine first repeats the steps of a workflow, and the options at the left are no longer cut off when the text in the Cloud box gets longer.
- Sorting Cloud Data Table by a text column no longer takes the memory of the longest text for every row.
- Models, distance matrices and tables that a Cloud widget made no longer stay in the machine's memory after you delete the widget or close its workflow. The same goes for some that were left when the connection was lost, or when you changed something just as the machine finished.
- Cloud settings no longer suggests a machine size for Cloud MDS after its data is gone.

## 1.0.4

- Works with orange-canvas-core 0.2.11, which new Orange installations get. It shows a security warning before it opens a workflow with settings it doesn't know as safe. Cloud Discretize and Cloud Feature Statistics no longer cause the warning, also in workflows saved by earlier versions. The taxi demo still does, because of Orange's own Feature Constructor: click **Load Unsafe** to open it.
- A Cloud widget's time and cost no longer include time its job spent on the machine waiting while another widget's steps were replayed, which that widget's time and cost already include.
- The taxi demo's timings and screenshots are from a new run on a Medium machine: 33 minutes for the whole workflow, 24 of them cross-validation, and $0.46 for the machine. A run just before it on the same machine type took 44 minutes and $0.61, so the docs give both. The 1.0.3 docs' explanation that Test & Score's time included waiting for the steps before it was wrong: its time is the cross-validation's own.
- Jobs that start at the same moment on a machine that has just started no longer fail now and then with "ImportError: cannot import name 'SklTreeClassifier' from partially initialized module 'Orange.classification.tree'".

## 1.0.3

- The Cloud settings dialog fits on a laptop's screen: it is no taller than the screen, its boxes scroll, and its buttons are always visible. Before, its bottom was off the screen unless the window was made full screen.
- The screenshots in the widgets' help pages and the README show the **Stop machine** button, and the taxi demo's timings are from a new run.

## 1.0.2

- Every Cloud widget has a **Stop machine** button next to **Cloud settings…**. It asks first, with the machine's price and cost so far, and then does what **Stop** in Cloud settings does.
- Quitting Orange while a cloud machine runs asks what to do with it: **Stop and quit** stops it before Orange quits, **Keep it running** leaves it running until its idle time is over, and **Cancel** keeps Orange open. A machine in Docker on your computer costs nothing, so quitting doesn't ask about it.
- Closing the last workflow window quits Orange also while the Cloud settings dialog is open.

## 1.0.1

- Orange's Add-ons dialog lists the add-on as "Cloud".
- Google Cloud: choosing a project checks its setup at once, also when its regions can't be listed. In a new project whose Compute Engine API is off, Cloud settings says so and offers **Enable APIs…**, and Start waits for the new project's check instead of keeping the previous project's result. AWS and Azure drop the previous profile's or subscription's result the same way.
- Google Cloud: after **Enable APIs…**, the project's regions and zones are listed without clicking Reload.
- Cloud settings: "Running for" counts from the machine's creation, like "Cost so far", instead of from its server's start.
- Cloud settings: while a new setup check waits (after choosing another region or size), the previous result is no longer shown as "ready".

## 1.0.0

The first release. Build workflows in Orange on your own computer as usual, and run the heavy computation on a machine in your own cloud account.

- **Three clouds:** Google Cloud, AWS and Azure, in your own project, account or subscription, signed in with the cloud's own command-line tool. Cloud settings has a page for each, with a setup check that says what is still missing and how to fix it. The same sizes on every cloud, from Small (4 vCPUs, 16 GB) up to at least 96 vCPUs and 768 GB, with each size's hourly price in your region.
- **Local mode:** the same machine runs in Docker on your computer, at no cost, for trying the add-on and for small data.
- **Your exact environment:** the machine installs your versions of Python, Orange and your add-ons when it starts, so learners, models and results travel between Orange and the machine unchanged.
- **Data stays in the cloud:** Cloud File loads CSV, Orange's `.tab` and Parquet files (also gzipped, also several with the same columns) into the machine's memory from your computer, a URL, or your cloud's storage (`gs://`, `s3://`, `az://`). Orange on your computer holds only a reference, and every result comes from all rows, never from a sample.
- **Cloud widgets:** Cloud File, Cloud Data Table, Cloud Feature Statistics, Cloud Distributions, Cloud Box Plot, Cloud Scatter Plot, Cloud Preprocess, Cloud Rank, Cloud Discretize, Cloud Purge Domain, Cloud Categories, Cloud Create Class, Cloud Learner, Cloud Test & Score (folds and learners in parallel), Cloud Predictions, Cloud k-Means, Cloud t-SNE, Cloud MDS, Cloud Distances and Cloud Hierarchical Clustering, each with a help page.
- **Orange's own widgets on cloud data:** Select Columns, Select Rows, Feature Constructor, Edit Domain, Continuize and Color record their steps, and the machine replays them on all rows. Learners come from Orange's learner widgets, and results go to Orange's ROC Analysis, Confusion Matrix and others. `docs/supported-widgets.md` lists which of Orange's widgets work on cloud data.
- **Demos:** a year of New York taxi trips (48.7 million rows; a one-month version for Small machines) and the 11-million-row HIGGS dataset, with workflows in `examples/` and measured timings and costs.
- **Costs in view:** each Cloud widget shows what its last job cost, Cloud settings shows the machine's cost so far, and the add-on keeps a record of every machine's cost on your computer. Machines stop by themselves after 30 minutes without work and after at most 12 hours, and cancel jobs that Orange no longer waits for. Stop deletes the machine with its disk and network rule.
- **Security:** each machine has its own random token and its own HTTPS certificate, which the add-on trusts exclusively; the network rule lets only your computer's IP address reach the machine; the storage for your files is private. Workflow files contain no credentials or connection settings, and the add-on sends no usage statistics.
- **Requirements:** Orange 3 on Python 3.10 or newer. Tested on macOS on Apple Silicon; Windows and Linux should work but aren't tested.
