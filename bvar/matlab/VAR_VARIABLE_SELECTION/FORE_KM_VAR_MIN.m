% Kuo and Mallick VAR variable-covariance selection

clear all;
clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

% Add path of random number generators
addpath('functions')

% Load Korobilis (2008) quarterly data
load ydata.dat;

Yraw = ydata;
%--------------------------DATA HANDLING-----------------------------------
[Traw m] = size(Yraw);

plag = 4; %choose number of lags
nfore = 4; %forecasts ahead


% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Yraw,plag);

n = (1+plag*m)*m; % total number of regression coefficients
nm = n-m; % number of restricted regression coefficients
p = (1+plag*m);
x1 = [ones(Traw-plag,1) ylag(plag+1:Traw,:)];

ind_restr = zeros(m,1);
% index which columns of x are not under restrictions
for ii=1:m
    ind_restr(ii,1)=(ii-1)*p+1;
end

% Form y matrix accordingly
% Delete first "L" rows to match the dimensions of X matrix
Yraw = Yraw(plag+1:Traw,:); % This is the final Y matrix used for the VAR
y1 = Yraw;
%Traw was the dimesnion of initial data. T is the number of actual 
%time series observations of ymat and xmat (final Y & X)
T=Traw-plag;
% ----------------Gibbs related preliminaries
nsave = 30000;   % Number of draws to save
nburn = 20000;  % Number of draws to discard
ntot = nsave + nburn;  % Number of total draws

T_thres = 72;
T_full = T;
anumber = T_full-T_thres+1;
MSFE_full = zeros(anumber,m,nfore);
MAFE_full = zeros(anumber,m,nfore);
BIAS_full = zeros(anumber,m,nfore);
PL_full = zeros(anumber,nfore);
DM_full = zeros(anumber,nsave,m,nfore);
for sample = T_thres:T_full
    disp(['Now you are running sample ' num2str(sample) ' of ' num2str(T_full)] )

    if sample <= T_full-nfore
        Yraw_f = Yraw(sample+1:sample+nfore,:); %Out-of-sample observations
    else
        Yraw_f = [Yraw(sample+1:T_full,:) ; NaN(nfore-(T_full-sample),m)];
    end
    
    y2 = y1(1:sample,:);
    y = y2(:);
    x2 = x1(1:sample,:);
    x = kron(eye(m),x2);
    T=sample;
    
beta_draws = zeros(nsave,n);
beta_draws_nor = zeros(nsave,n);
gamma_draws = zeros(nsave,n);
sigma_draws = zeros(nsave,m,m);
sigma_draws_nor = zeros(nsave,m,m);
y_foredraws = zeros(nsave,nfore,m);
PL_draws = zeros(nsave,nfore);
% ----------------Set priors
% beta_MIN ~ N(b0_MIN,D0_MIN)
B0_MIN = [zeros(1,m); 1*eye(m); zeros((plag-1)*m,m)];
b0 = B0_MIN(:);   

pi_1 = 1;
pi_2 = 0.1;
pi_3 = 10^2;
    
% Now get residual variances of univariate p-lag autoregressions. Here
% we just run the AR(p) model on each equation, ignoring the constant
% and exogenous variables (if they have been specified for the original
% VAR model)
sigma_sq = zeros(m,1); % vector to store residual variances
for i = 1:m
    % Create lags of dependent variable in i-th equation
    Ylag_i = mlag2(Yraw,plag);       
    Ylag_i = Ylag_i(plag+1:T,:);
    % Dependent variable in i-th equation
    Y_i = Yraw(plag+1:T,i);
    % OLS estimates of i-th equation
    beta_i = inv(Ylag_i'*Ylag_i)*(Ylag_i'*Y_i);       
    sigma_sq(i,1) = (1./(T-p+1))*(Y_i - Ylag_i*beta_i)'*(Y_i - Ylag_i*beta_i);
end

% Now define prior hyperparameters.
% Create an array of dimensions K x M, which will contain the K diagonal
% elements of the covariance matrix, in each of the M equations.
V_i = zeros(1+plag*m,m);
   
% index in each equation which are the own lags
ind_MIN = zeros(m,plag);   
for i=1:m
    ind_MIN(i,:) = 1+i:m:(1+plag*m);
end
ind_const = 1:p:n;
for i = 1:m  % for each i-th equation
    for j = 1:(1 + plag*m)   % for each j-th RHS variable
        if j==1
            V_i(j,i) = pi_3*sigma_sq(i,1); % variance on constant                
        elseif find(j==ind_MIN(i,:))>0
            V_i(j,i) = pi_1./(ceil((j-1)/m)^2); % variance on own lags           
        elseif j < 2 + plag*m 
            for kj=1:m
                if find(j==ind_MIN(kj,:))>0
                    ll = kj;                   
                end
            end
            V_i(j,i) = (pi_2*sigma_sq(i,1))./((ceil((j-1)/m)^2)*sigma_sq(ll,1));
        else
            V_i(j,i) = pi_3*sigma_sq(i,1); % variance on exogenous variables
        end        
    end
end

% Now D0_Min is a diagonal matrix with diagonal elements the V_i   
D0_MIN = diag(V_i(:));  % this is the prior variance of the vector a
D0_inv = inv(D0_MIN);

% gamma_j ~ Bernoulli(1,p_j), for j = 1,...,p
p_j = 0.5*ones(n,1);

% sigma ~ iWishart(a,eta)
a = 0;
eta = 1*eye(m);
eta_inv = 0*inv(eta);

% Initialize parameters
gamma = ones(n,1);
beta_OLS = inv(x'*x)*(x'*y);
beta_OLS2 = inv(x2'*x2)*(x2'*y2);
sse = (y2 - x2*beta_OLS2)'*(y2 - x2*beta_OLS2);
sigma = sse./(T-(p-1));
rd = inv(sigma);
stop;
tic;
for irep = 1:ntot
    if mod(irep,500)==0
        disp(irep)
        toc;
    end
    V=kron(rd,eye(T));
    x_star = (ones(T*m,1)*gamma').*x;
    % update beta
    beta_var = inv(D0_inv + x_star'*V*x_star);
    beta_mean = beta_var*(D0_inv*b0 + x_star'*V*y);
    beta = beta_mean + chol(beta_var)'*randn(n,1);
        
    beta_mat = zeros(p,m);
    for i=1:m
        beta_mat(:,i) = beta((i-1)*p+1:i*p,:);
    end
    
%     % It is preferable to draw each gamma(j) in random order
%     ind_perm = randperm(n)';
%     % update gamma
%     for kk = 1:n
%         j = ind_perm(kk);
%         if sum(find(ind_restr==j))>0
%         else
%         theta = beta.*gamma;
%         theta_j_star = theta;
%         theta_j_star_star = theta;
%         theta_j_star(j) = beta(j);
%         theta_j_star_star(j) = 0;
%         c_j = p_j(j)*exp(-0.5*(y - x*theta_j_star)'*V*(y - x*theta_j_star));
%         d_j = (1-p_j(j))*exp(-0.5*(y - x*theta_j_star_star)'*V*(y - x*theta_j_star_star));
%         p_j_tilde = c_j / (c_j+d_j);
%         gamma(j) = bernoullirnd(p_j_tilde);
%         end
%     end
        
    gamma_mat = zeros(p,m);
    for i=1:m
        gamma_mat(:,i) = gamma((i-1)*p+1:i*p,:);
    end
        
    theta = beta_mat.*gamma_mat;
    % update sigma
    R_1 = inv(eta_inv + (y2 - x2*theta)'*(y2 - x2*theta));
    R_2 = (a + T);
    rd = wish(R_1,R_2);
    sigma=inv(rd);
    
    % Save draws
    if irep > nburn
        beta_draws(irep-nburn,:) = beta;
        gamma_draws(irep-nburn,:) = gamma;
        sigma_draws(irep-nburn,:,:) = sigma;
    
        % Now do h-step ahead forecasting
        X_FORE = [y2(T,:) x2(T,2:m*(plag-1)+1)];
        beta_fore = theta';
        miu = [beta_fore(:,1) ; zeros(m*(plag-1),1)];
        BETA_FORE = [beta_fore(:,2:end); eye(m*(plag-1)) zeros(m*(plag-1),m)];
        y_fore = zeros(nfore,m);
        VAR_MEAN = 0;
        for ii = 1:nfore              
            VAR_MEAN =  VAR_MEAN + (BETA_FORE^(ii-1))*miu;   
            FORECASTS = VAR_MEAN + (BETA_FORE^ii)*X_FORE';          
            y_fore(ii,:) = FORECASTS(1:m,:)';   
            PL_draws(irep-nburn,ii) = mvnpdf(Yraw_f(ii,:),y_fore(ii,:),sigma);
        end
        y_foredraws(irep-nburn,:,:) = y_fore;    
    end
end


% Get posterior predictive median
med_forecast = squeeze(median(y_foredraws,1));
% Now calculate the statistics of interest
for i_I = 1:nfore
    DM_full(sample-T_thres+1,:,:,i_I) = (squeeze(y_foredraws(:,i_I,:)) - repmat(Yraw_f(i_I,:),nsave,1)).^2;
    BIAS_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:));
    MSFE_full(sample-T_thres+1,:,i_I) = (med_forecast(i_I,:) - Yraw_f(i_I,:)).^2;
    MAFE_full(sample-T_thres+1,:,i_I) = abs(med_forecast(i_I,:) - Yraw_f(i_I,:));
    PL_full(sample-T_thres+1,i_I)   =  mean(PL_draws(:,i_I));
end

end
cd D:\MATLAB_CODE\VAR_variable_selection\Results;
model='KM_VAR_MIN_U';
save(sprintf('%s_%g_%g.mat',model,plag,nfore),'-mat');
cd D:\MATLAB_CODE\VAR_variable_selection;


toc;