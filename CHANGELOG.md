# Changelog

The changes in each release of orange3-cloud.

## Unreleased

- What you select in Cloud Data Table, Cloud Distributions, Cloud Box Plot and Cloud Scatter Plot goes on as a cloud table, as in Orange: "Selected Data" has the selected rows, and "Data" all rows with a "Selected" column. The machine picks the rows, so a selection of millions works like one of ten. It is saved with the workflow. In Cloud Scatter Plot, dragging now selects: choose Pan or Zoom below the options to move the plot, or zoom with the mouse wheel.
- New widget **Cloud Concatenate**: puts the rows of two or more cloud tables into one on the machine, with the options of Orange's Concatenate (a primary table, all or only the common columns, a column that says which table a row is from).
- New widget **Cloud Data Sampler**: draws a random sample of a cloud table's rows on the machine, with the options of Orange's Data Sampler (a proportion, a number of rows, cross validation, bootstrap, stratified), and gives the remaining rows too. With "Replicable" on, it draws the rows that Orange's widget draws.
- New widget **Cloud Randomize**: shuffles the values of the target, the features or the metas on the machine, as Orange's Randomize.
- New widget **Cloud Unique**: keeps the first, last, middle or a random row of each group of rows with the same values in the columns you choose, or only the rows that have no equal, as Orange's Unique.
- New widget **Cloud Aggregate Columns**: adds the sum, product, minimum, maximum, mean, variance, median or number of non-zero values of several columns as a new column, as Orange's Aggregate Columns.
- New widget **Cloud Split**: splits a text or categorical column with several values in it (`Python;SQL`) into a column for each value found on all rows, as Orange's Split. The machine counts the values first, and refuses a column that would give too many. The machine's message for Orange's own Split names it.
- New widget **Cloud Merge Data**: puts the columns of a second cloud table next to the matching rows of the first one, as Orange's Merge Data: all rows, only the matching ones, or those of both tables. Rows match by one or several pairs of columns, by the row index, or by the identity that rows keep in all tables made from the same loaded table. The machine matches the rows first and refuses a result that wouldn't fit in its memory. With several conditions of different kinds, it also finds matches that Orange's widget misses (a categorical with a text column, together with a pair of numeric ones).
- New widget **Cloud Select by Data Index**: finds the rows of a subset, for example a sample or a selection, in the cloud table that it comes from, as Orange's Select by Data Index, and gives the matching rows, the other ones, and all rows with a "Selected" column.
- New widget **Cloud Group By**: a row for each group of rows with the same values in the columns you choose, with any of 18 aggregations of the other ones (mean, median, quartiles, mode, sum, concatenated texts, counts, ...), as Orange's Group by. Columns with very many different values make as many groups without a long wait. It computes with all decimals of a column that shows none, where Orange's widget cuts them off.
- New widget **Cloud Pivot Table**: counts, means, sums, ... of all rows for each pair of values of two columns, with totals, as Orange's Pivot Table. Select cells, rows, columns or totals to send the rows behind them on as a cloud table. When some categories don't occur in the data, it sends the rows of the selected cells, where Orange's widget sends others.
- New widget **Cloud Melt**: makes a row for each value of a table, with what names its row, the column that it is from and the value, as Orange's Melt. The machine finds the columns that can name the rows, and counts the rows of the result before it makes any.
- New widget **Cloud Transpose**: turns the rows of a cloud table into columns, as Orange's Transpose, and back. Every row becomes a column, so it refuses a table with more than 5,000 rows; you can set another limit, up to 20,000.
- New widget **Cloud Impute**: fills in missing values with the methods of Orange's Impute, a default one and others for single columns: the average or most frequent value, a distinct value, a model (a simple tree, or the learner that you connect), random values, a fixed value, or removing the rows. The machine learns from all rows and trains several models at once. A model trained on the result fills in the missing values of other data in the same way.
- New widget **Cloud Save Data**: saves a cloud table as `.tab`, CSV or Parquet, also compressed (`.gz`): in the add-on's storage in your cloud account, at another place in that cloud's storage, or on your computer. The machine writes the file and sends it straight to the storage. It gets no access to your storage for that: the add-on signs a short-lived link for this one file. A file appears only when it is complete, and another file at the place is replaced only after you agree. Cloud File loads the file again with the same columns, categories and rows.
- New widget **Cloud Create Instance**: makes a row from values that you set, starting from the median or most frequent value of each column on all rows, and gives it alone and added to the cloud table, as Orange's Create Instance.
- New widget **Cloud Data Info**: a cloud table's size, its columns by type and role, its missing values on all rows, its memory on the machine, where it came from and the steps that led to it.
- New widget **Cloud Violin Plot**: the distribution of a numeric column in each group of rows, as Orange's Violin Plot, with its kernels, scales and box plot, from all rows: a million of them take the machine a fraction of a second. For tables of up to 20,000 rows it also draws a dot or a line for each row. Drag along a violin to send the rows with these values on as a cloud table. Columns can be listed by how much they differ between the groups.
- New widget **Cloud Line Plot**: the mean, the range and the standard deviation of each numeric feature in each group of rows, as Orange's Line Plot, from all rows, and a line for each row of a table with up to 20,000. Draw a line over the plot to send the rows whose lines it crosses on as a cloud table: the machine finds them among all rows, also when there are too many to draw.
- New widget **Cloud Bar Plot**: a bar for each row, as Orange's Bar Plot, for tables with up to 20,000 rows, such as the groups of Cloud Group By. For a larger table it asks you to aggregate the rows first, where Orange's widget draws only the first 200.
- New widget **Cloud Mosaic Display**: how many rows have each combination of the values of up to four columns, as Orange's Mosaic Display, counted on all rows, and in each cell the distribution of a class or the difference from the expected number. "Find Informative Mosaics" scores the combinations of columns on the machine, and shows the best ones while it goes on. Select cells to send their rows on as a cloud table.
- New widget **Cloud Sieve Diagram**: the observed and the expected number of rows for each pair of values of two columns, with the χ² test, as Orange's Sieve Diagram, on all rows. "Score Combinations" ranks all pairs of columns on the machine. On large tables, where Orange's scores of the strongest pairs are all 0, it still tells them apart.
- New widget **Cloud Heat Map**: the numeric features as colors, as Orange's Heat Map, with clustering of rows and columns, splits, annotations and legends. The machine merges the rows of a table with more than 20,000 into up to 500 clusters by k-means, from all rows, and the widget says how many rows each line stands for. Select lines to send their rows on as a cloud table.
- **Cloud File** reads text files whose texts or column names have several lines, and times with fractions of a second to the last digit. A text time outside the years that the machine can count in nanoseconds no longer stops the load.
- **Cloud Feature Statistics** draws at most 100 bars in its small histograms. A categorical column with a million values, such as Cloud Melt can make, took it 48 s.
- **Cloud Data Table** shows the first 1,000 characters of longer texts. A few texts with a million characters kept Orange busy for most of a minute.
- New widgets **Cloud Upload** and **Cloud Download**. Cloud Upload sends a table from your computer to the machine, for example from Datasets, Paint Data or SQL Table, and sends the same table only once. Cloud Download brings all rows of a cloud table to your computer for any other widget, and asks first when the table is large for your computer's memory. The columns and values stay exactly the same both ways. A table that was transposed on your computer keeps its old columns, so Cloud Transpose can turn it back. Tables from Orange's Create Instance can be uploaded too.
- The Cloud widgets' message for local data names Cloud Upload.
- Cloud Rank works on tables with sparse data.
- The colors that you give columns with Orange's Color stay when a Cloud widget changes the table.
- The machine's memory no longer fills up with the tables that it makes for the steps and selections of a workflow. When work needs their memory, those unused longest go, and are made again when a widget needs them. Before, they stayed until the machine stopped, and the machine then refused new steps with "Choose a larger machine size".
- New input for Cloud Data Table, Cloud Learner, Cloud Predictions and Cloud Test & Score, or closing them, also stops the machine's work on the steps before them. A job that is cancelled at its very end no longer leaves its table in the machine's memory.
- Sorting Cloud Data Table by a text column no longer takes the memory of the longest text for every row.
- Cloud Box Plot also shows the rows whose value is missing, in gray, as Orange's Box Plot does.
- Steps after a cloud table no longer fail with "ImportError: ('PyQt6', 'PyQt5', …)" once one of Orange's own widgets that color their display by a column, such as Column Statistics, has been connected to the table.
- On Azure, Start no longer fails now and then with "The machine stopped while starting (stopped)." Azure can show a machine as stopped for a moment while it creates it.
- [docs/supported-widgets.md](docs/supported-widgets.md) covers every widget of Orange 3.41, also the learner widgets, model viewers and distance widgets it left out.

## 1.0.4

- Works with orange-canvas-core 0.2.11, which new Orange installations get. It shows a security warning before it opens a workflow with settings it doesn't know as safe. Cloud Discretize and Cloud Feature Statistics no longer cause the warning, also in workflows saved by earlier versions. The taxi demo still does, because of Orange's own Feature Constructor: click **Load Unsafe** to open it.
- A Cloud widget's time and cost no longer include time its job spent on the machine waiting while another widget's steps were replayed, which that widget's time and cost already include.
- The taxi demo's timings and screenshots are from a new run on a Medium machine: 33 minutes for the whole workflow, 24 of them cross-validation, and $0.46 for the machine. A run just before it on the same machine type took 44 minutes and $0.61, so the docs give both. The 1.0.3 docs' explanation that Test & Score's time included waiting for the steps before it was wrong: its time is the cross-validation's own.
- Jobs that start at the same moment on a machine that has just started no longer fail now and then with "ImportError: cannot import name 'SklTreeClassifier' from partially initialized module 'Orange.classification.tree'".

## 1.0.3

- The Cloud settings dialog fits on a laptop's screen: it is no taller than the screen, its boxes scroll, and its Close and "Notify me" buttons are always visible. Before, its bottom was off the screen unless the window was made full screen.
- The screenshots in the widgets' help pages and the README show the **Stop machine** button, and the taxi demo's timings are from a new run.

## 1.0.2

- Every Cloud widget has a **Stop machine** button next to **Cloud settings…**. It asks first, with the machine's price and cost so far, and then does what **Stop** in Cloud settings does.
- Quitting Orange while a cloud machine runs asks what to do with it: **Stop and quit** stops it before Orange quits, **Keep it running** leaves it running until its idle time is over, and **Cancel** keeps Orange open. A machine in Docker on your computer costs nothing, so quitting doesn't ask about it.
- Closing the last workflow window quits Orange also while the Cloud settings dialog is open.

## 1.0.1

- The Cloud settings dialog's "Notify me about the hosted version" button works: it opens the [roadmap issue for a hosted service](https://github.com/ggaammdev/orange3-cloud/issues/13), where you can upvote it and subscribe to its updates.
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
