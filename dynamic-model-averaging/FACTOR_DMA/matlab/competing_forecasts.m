% Online prediction using DMA (based on Raftery et al .(2007))
%
% Alternative forecasting models for comparison with DMA
%
% Written on 21/03/2008
% Dimitris Korobilis,
% University of Strathclyde


clear all;
clc;

% Forecasting d-steps ahead
d=1;

%-----------------------------LOAD DATA------------------------------------
% Load monthly UK data
load UKdata.mat;
load namesX.mat;
load yearlab.mat;
load prices.dat;
xraw=UKdata;

% Choose the dependent variable
% 68 is IOP
% 116 is CPI
dep_var = 68;
Yraw_full = yfcsta(xraw(:,dep_var),5,d);
Yraw_full_lags = xraw(:,dep_var);

% Now correct sizes
Y = Yraw_full(1:end-d,:);
Yraw_full_lags = Yraw_full_lags(1:end-d,:);
xraw = xraw(1:end-d,:);                            


% Now standardize and demean the data
xraw = xraw./repmat(std(xraw,1),size(xraw,1),1);

% Define end-of-sample period, after which the first forecast is generated.
% First date in the sample is 1990.M1
date = cellstr('1995.M12');                    %  <----------------***** GARY *****
t0 = find(strcmp(yearlab,date)==1);

% Define factor indices
ind_int    = [19 20 21 22 23 24 25 26 32 33 34 35 36 37 38 39 40 41];
ind_out    = [2 3 4 5 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84];
ind_price  = [6 30 31 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132];
ind_demand = [7 8 9 10 11 12 13 14 15 16 17 18 50 51 52 53 54 55 56 57 85 86 87 88 89 90 91 92 93 94 95 133 134 135];
ind_fin    = [27 28 29 42 43 44 45 46 47 48 49 96 136 137 138 139 140];
ind_house  = [58 59 60];
ind_money  = [61 62 63 64 65 66 67];
ind_labour = [97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115];
                          
% Now extract factors from observed data
fint    = extract(xraw(1:t0,ind_int),1);
fout    = extract(xraw(1:t0,ind_out),1);
fprice  = extract(xraw(1:t0,ind_price),1);
fdemand = extract(xraw(1:t0,ind_demand),1);
ffin    = extract(xraw(1:t0,ind_fin),1);
fhouse  = extract(xraw(1:t0,ind_house),1);
fmoney  = extract(xraw(1:t0,ind_money),1);
flabour = extract(xraw(1:t0,ind_labour),1);

% Define matrix of predictors
X = [fint fout fprice fdemand ffin fhouse fmoney flabour];

% Number of observations and dimension of X and Y
T = size(Y,1);

% Number of exogenous predictors
h = size(X,2);

% Number of lags:                                 %  <----------------***** GARY *****
plag = 1; % plag is number of lags of the endogenous variable
hlag = 1; % hlag is number of EXTRA lags of the exogenous variables
LAGS = max(plag,hlag);

% ===================================| Create lagged depended variable|=========================
% Generate lagged Y matrix.
xlag = mlag2(X,hlag);
xlag = xlag(LAGS+1:t0,:);

m = 1 + plag +  h*(hlag+1); % m is the number of elements in the state vector
% Create X_t
z_t = [X(LAGS+1:t0,:) xlag];
Z_t = [ones(t0-LAGS,1) Yraw_full_lags(1:t0-LAGS,:)];
x_t = [Z_t z_t];


% Redefine FAVAR variables y
y_t = Y(LAGS+1:T,:);

% Time series observations
yearlab = yearlab(LAGS+d+1:T+d,:);
T=size(y_t,1);
t0=size(z_t,1);

% create vector with names of variables
namesARY = cell(plag,1);
for ii = 1:plag
    ff = 'ARY_1';
    fg = strrep(ff, '1', num2str(ii));
    namesARY{ii,1} =  fg;
end

namesARX = cell(h*(hlag+1),1);
for ii = 1:hlag+1
    for j = 1:h   
        namesARX{(ii-1)*h + j,1} = [namesX{j,1} '_' num2str(ii)];  %#ok<*USENS>
    end
end

test1=cell(1,1);
test1{1,1} = 'constant';
%Xnames = ['constant'; namesARY ; namesARX ]; %This vector contains the names of the variables in x_t
Xnames = [test1; namesARY ; namesARX ]; %This vector contains the names of the variables in x_t

%----------------------------PRELIMINARIES---------------------------------
% Define the sample that will be used for forecasting
t=T;
%t = ceil(T/2);

%========= PRIORS:
%-------- Now set prior means and variances (_prmean / _prvar)
% theta_0 ~ N(theta_OLS, Var(theta_OLS))
%theta_OLS = (y_t(1:t,:)'/x_t(1:t,:)')';
%theta_0_prmean = theta_OLS;
theta_0_prmean = zeros(m,1);
%temp = (y_t(1:t,:)'/x_t(1:t,:)')';
%s_02 = temp(1,1).^2 + var(y_t(1:t,:));
%theta_0_prvar = 0.1*diag([s_02./100]);% (var(y_t(1:t,:))./var(x_t(1:t,2:end)))']);
theta_0_prvar = 100*eye(m);

% Define forgetting factor:
lamda = 0.93;

log_PL=zeros(t,1);
y_t_pred=zeros(t,1);
y_t_OLS_full=zeros(t,1);
y_t_OLS_2lags=zeros(t,1);
y_t_RW=zeros(t,1);
theta_pred=zeros(m,t);
R_t=zeros(m,m,t);
e_t=zeros(1,t);
xRx=zeros(1,t);
A_t=zeros(1,t);
V_t=zeros(1,t);
theta_update=zeros(m,t);
theta_recOLS_full=zeros(m,t);
theta_recOLS_2lags=zeros(plag+1,t);
S_t=R_t;
%----------------------------- END OF PRELIMINARIES ---------------------------
tic;
for irep = 1:t
    
    if irep>t0
        % Extract new factors using the new observation
        fint    = extract(xraw(1:(irep+LAGS),ind_int),1);
        fout    = extract(xraw(1:(irep+LAGS),ind_out),1);
        fprice  = extract(xraw(1:(irep+LAGS),ind_price),1);
        fdemand = extract(xraw(1:(irep+LAGS),ind_demand),1);
        ffin    = extract(xraw(1:(irep+LAGS),ind_fin),1);
        fhouse  = extract(xraw(1:(irep+LAGS),ind_house),1);
        fmoney  = extract(xraw(1:(irep+LAGS),ind_money),1);
        flabour = extract(xraw(1:(irep+LAGS),ind_labour),1);
       
        % Define matrix of predictors
        X = [fint fout fprice fdemand ffin fhouse fmoney flabour];
        
        % Create lags of exogenous variables X       
        xlag = mlag2(X,hlag);
        xlag = xlag(LAGS+1:irep+LAGS,:);
        % Create X_t
        z_t = [X(LAGS+1:irep+LAGS,:) xlag];
        Z_t = [ones(irep,1) Yraw_full_lags(1:irep,:)];
        x_t = [Z_t z_t];
    end            
    
    % Predict
    if irep==1
        theta_pred(:,irep) = theta_0_prmean;  % this is eq.(3)
        R_t(:,:,irep) = (1./lamda)*theta_0_prvar;  % this is eq.(5)
    else
        theta_pred(:,irep) = theta_update(:,irep-1);    % this is eq.(3)
        R_t(:,:,irep) = (1./lamda)*squeeze(S_t(:,:,irep-1));     % this is eq.(5)
    end
    
    y_t_pred(irep,:) = x_t(irep,:)*theta_pred(:,irep);  % this is one step ahead prediction
    
    % Update
    e_t(:,irep) = y_t(irep,:) - x_t(irep,:)*theta_pred(:,irep);  % this is one step ahead prediction error
    xRx(:,irep) = x_t(irep,:)*squeeze(R_t(:,:,irep))*x_t(irep,:)';
    % Update V_t - measurement error covariance matrix, see Equation (10)
    if irep<20
        A_t(:,irep) = (1/irep)*(e_t(:,irep).^2 - x_t(irep,:)*squeeze(R_t(:,:,irep))*x_t(irep,:)');
        if A_t(:,irep)>0
            V_t(:,irep) = A_t(:,irep);
        else
            if irep==1;
                V_t(:,irep) = 0.01; %abs(A_t(:,irep));
            else
                V_t(:,irep) = V_t(:,irep-1);
            end
        end
    else
        A_t(:,irep) = (1/20)*sum(e_t(:,irep-20+1:irep).^2 - xRx(:,irep-20+1:irep));
        if A_t(:,irep)>0
            V_t(:,irep) = A_t(:,irep);
        else
            V_t(:,irep) = V_t(:,irep-1);
        end
    end
    
  
    %update theta[t]
    theta_update(:,irep) = theta_pred(:,irep) + squeeze(R_t(:,:,irep))*x_t(irep,:)'*inv(V_t(:,irep) + x_t(irep,:)*squeeze(R_t(:,:,irep))*x_t(irep,:)')*e_t(:,irep);      % this is eq.(7)
    S_t(:,:,irep) = squeeze(R_t(:,:,irep)) - squeeze(R_t(:,:,irep))*x_t(irep,:)'*inv(V_t(:,irep) + x_t(irep,:)*squeeze(R_t(:,:,irep))*x_t(irep,:)')*x_t(irep,:)*squeeze(R_t(:,:,irep));   % this is eq.(8)
    
    % recursive OLS forecasts (just for comparisons)
    if irep==1
        theta_recOLS_full(:,irep)=zeros(m,1);
        theta_recOLS_2lags(:,irep)=zeros(plag+1,1);
        y_t_OLS_full(irep,1) = 0;
        y_t_OLS_2lags(irep,1) = 0;
        y_t_RW(irep,1) = Yraw_full_lags(irep,1);
    else
        theta_recOLS_full(:,irep)=(y_t(1:irep-1,:)'/x_t(1:irep-1,:)')';
        theta_recOLS_2lags(:,irep)=(y_t(1:irep-1,:)'/x_t(1:irep-1,1:plag+1)')';
        y_t_OLS_full(irep,1) = x_t(irep-1,:)*theta_recOLS_full(:,irep);
        y_t_OLS_2lags(irep,1) = x_t(irep-1,1:plag+1)*theta_recOLS_2lags(:,irep);
        y_t_RW(irep,1) = Yraw_full_lags(irep,1);
    end
    
    % log PL for full model
    variance = V_t(:,irep) + xRx(:,irep);
    mean = x_t(irep,:)*theta_pred(:,irep);
    f_l = (1/sqrt(2*pi*variance))*exp(-.5*(((y_t(irep,:) - mean)^2)/variance)); %normpdf(y_t(irep,:),mean,sqrt(variance));
    log_PL(irep,1) = log(f_l);
end

nst=t0;
MSFE_DMA = (y_t - y_t_pred).^2;
MSFE_OLS_full = (y_t - y_t_OLS_full).^2;
MSFE_OLS_2lags = (y_t - y_t_OLS_2lags).^2;
MSFE_RW = (y_t - y_t_RW).^2;
MAFE_DMA = abs(y_t - y_t_pred);
MAFE_OLS_full = abs(y_t - y_t_OLS_full);
MAFE_OLS_2lags = abs(y_t - y_t_OLS_2lags);
MAFE_RW = abs(y_t - y_t_RW);


disp('DMA model')
disp([sum(log_PL(nst+1:end)) sum(MSFE_DMA(nst+1:end)) sum(MAFE_DMA(nst+1:end))])
disp('OLS full')
disp([sum(MSFE_OLS_full(nst+1:end)) sum(MAFE_OLS_full(nst+1:end))])
disp('OLS AR1')
disp([sum(MSFE_OLS_2lags(nst+1:end)) sum(MAFE_OLS_2lags(nst+1:end))])
disp('RW')
disp([sum(MSFE_RW(nst+1:end)) sum(MAFE_RW(nst+1:end))])




toc;
