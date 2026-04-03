function [y_t,x_t,M,K,t] = create_PVAR(Y,p)

% Number of observations and dimension of X and Y
t = size(Y,1); % t is the time-series observations of Y
M = size(Y,2); % M is the dimensionality of Y
% ===================================| VAR EQUATION |==============================
% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Y,p);    % Y is [T x M]. ylag is [T x (Mp)]
ylag = ylag(p+1:t,:);
[x_t,K] = create_RHS(ylag,M,p,t);  % Form RHS matrix X_t = [1 y_t-1 y_t-2 ... y_t-k] for t=1:T
y_t = Y(p+1:t,:);     % Redefine VAR variables y
t=size(y_t,1);        % Time series observations