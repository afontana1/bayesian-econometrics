VBDVS_CODE.zip    
This is code that replicates the results in Koop and Korobilis (2022) Bayesian dynamic variable selection in 
high dimensions. The code is written and tested in MATLAB 2022b, and it relies on the Statistics and Machine 
Learning Toolbox.

There are two subfolders, one is named MONTE_CARLO and replicates the results in Section C of the Online 
Supplement. The other subfolder, EMPIRICAL_EXERCISE, replicates the forecasting results presented in Section 
4 of the paper.


Folder MONTE_CARLO:

PLOT_Figures_1_2.m  : Run this code to replicate Figures C1 & C2 in the Online Supplement. Just run the code
                      without changing settings and wait for the figures to be produced.

MONTE_CARLO.m       : This code should be used to produce Table C1 in the Online Supplement. You need to run 
                      it several times, each time with a different configuration of sample T and number of 
                      predictors p, as in the Table. The code prints the MSD statistic at the end of each run.
                      Computing times are available in the vector "Etimes" (use the command mean(Etimes) to get
                      the average seconds of each algorithm per Monte Carlo iteration).


Folder EMPIRICAL_EXERCISE:

FULL_SAMPLE.m       : This code produces Figures 1, 2, 3 and 4 presented in Section 4 of the paper. You don't 
                      have to change anything, just press run and wait a couple of minutes.

FORECASTING.m       : Use this code to replicate the forecasting exercise. Given that it takes time to run the
                      recursive forecasting exercise you need to run this separately for each variable (GDP 
                      deflator, PCE deflator, CPI, Core CPI) and for each forecast horizon h=1,4,8,12. Once you 
                      do a single forecasting run (e.g. choose GDP deflator and h=1) the code prints a summary
                      of MSFEs, MAFEs, and ALPLs.                              

CUMSUM_PLOTS.m      : After you have generated all .mat files from FORECASTING.m, run this code to create the
                      two figures with cumulative sums of squared forecast errors (figures 5-6).


