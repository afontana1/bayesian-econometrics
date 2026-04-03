function [y,mm,ss] = standardize(x)

% Function to make your data have mean 0 and variance 1.
% Data in x are Txp, i.e. T time series observations times p variables
mm = mean(x,1);
ss = std(x);
y = (x - repmat(mm,size(x,1),1))./repmat(ss,size(x,1),1);