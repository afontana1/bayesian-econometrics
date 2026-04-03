% TVP-VAR Time varying structural VAR with stochastic volatility
% ------------------------------------------------------------------------------------
% This code implements the TVP-VAR model as in Primiceri (2005). See also
% the monograph, Section 4.2 and Section 3.3.2.
% ************************************************************************************
% The model is:
%
%     Y(t) = B0(t) + B1(t)xY(t-1) + B2(t)xY(t-2) + e(t) 
% 
%  with e(t) ~ N(0,SIGMA(t)), and  L(t)' x SIGMA(t) x L(t) = D(t)*D(t),
%             _                                          _
%            |    1         0        0       ...       0  |
%            |  L21(t)      1        0       ...       0  |
%    L(t) =  |  L31(t)     L32(t)    1       ...       0  |
%            |   ...        ...     ...      ...      ... |
%            |_ LN1(t)      ...     ...    LN(N-1)(t)  1 _|
% 
% 
% and D(t) = diag[exp(0.5 x h1(t)), .... ,exp(0.5 x hn(t))].
%
% The state equations are
%
%            B(t) = B(t-1) + u(t),            u(t) ~ N(0,Q)
%            l(t) = l(t-1) + zeta(t),      zeta(t) ~ N(0,S)
%            h(t) = h(t-1) + eta(t),        eta(t) ~ N(0,W)
%
% where B(t) = [B0(t),B1(t),B2(t)]', l(t)=[L21(t),...,LN(N-1)(t)]' and
% h(t) = [h1(t),...,hn(t)]'.
%
% ************************************************************************************
%   NOTE: 
%      There are references to equations of Primiceri, "Time Varying Structural Vector
%      Autoregressions & Monetary Policy",(2005),Review of Economic Studies 72,821-852
%      for your convenience. The definition of vectors/matrices is also based on this
%      paper.
% ------------------------------------------------------------------------------------

clear all; close all; clc;
randn('state',sum(100*clock)); %#ok<*RAND>
rand('twister',sum(100*clock));

addpath('data')
addpath('functions')

%----------------------------PRELIMINARIES---------------------------------
% Set some Gibbs - related preliminaries
nrep = 10000;       % Number of replications
nburn = 1000;      % Number of burn-in-draws
it_print = 100;    % Print in the screen every "it_print"-th iteration

p = 2;             % p is number of lags in the VAR part

% Use prior
prior = 1;         % 1: Training sample a-la Primiceri
                   % 2: Minnesota prior
                   % 3: Minneosota-type prior (KOOP)
                   % 4: Full Bayes shrinkage prior
                   
% Prior hyperparameters
tau = 44;          % Training sample size (Primceri prior)
alpha_bar = 1;     % Shrinkage coefficient on intercepts (Minn prior)
gamma = .1;        % Shrinkage coefficient on lags (Minn prior)                  

stand_data = 0;    % 0: leave data untouched, 1: standardize data
%----------------------------------LOAD DATA----------------------------------------
% Load monthly US data
load y2.dat;
load yearlab.mat;
ydata=y2;
%Standardize data
if stand_data == 1
    Y = standardize(ydata);
else
    Y = ydata;
end

% Number of observations and dimension of X and Y
t=size(Y,1); % t is the time-series observations of Y
M=size(Y,2); % M is the dimensionality of Y
numa = M*(M-1)/2; % Number of lower triangular elements of A_t (other than 0's and 1's)
% ===================================| VAR EQUATION |==============================
% Generate lagged Y matrix. This will be part of the X matrix
ylag = mlag2(Y,p); % Y is [T x M]. ylag is [T x (Mp)]
% Form RHS matrix X_t = [1 y_t-1 y_t-2 ... y_t-k] for t=1:T
ylag = ylag(tau+1:end,:);

K = M + p*(M^2); % K is the number of elements in the state vector
% Create Z_t matrix.
Z = zeros((t-tau)*M,K);
for i = 1:t-tau
    ztemp = eye(M);
    for j = 1:p        
        xtemp = ylag(i,(j-1)*M+1:j*M);
        xtemp = kron(eye(M),xtemp);
        ztemp = [ztemp xtemp];  %#ok<AGROW>
    end
    Z((i-1)*M+1:i*M,:) = ztemp;
end

% Redefine FAVAR variables y
y = Y(tau+1:end,:)';

% Time series observations
t=size(y,2);   % t is now 215 - p - tau = 173
x = [ones(t,1) ylag];
%========= PRIORS:
if prior == 1
    % To set up training sample prior a-la Primiceri, use the following subroutine
%     [B_OLS,VB_OLS,A_OLS,sigma_OLS,VA_OLS]= ts_prior(Y,tau,M,p);
    [B_OLS,VB_OLS,sigma_OLS] = ts_prior_ols(Y,Z,M,p,tau);
    sigma_OLS = diag(sigma_OLS);
    A_OLS = zeros(numa,1);
    VA_OLS = eye(numa);
elseif prior == 2
    [B_OLS,VB_OLS,Sigma_0] = Minn_prior_LITT(y',ylag,alpha_bar,gamma,M,p,K,t);
    sigma_OLS = log(diag(Sigma_0));
    A_OLS = zeros(numa,1);
    VA_OLS = eye(numa);
elseif prior == 3       
    [B_OLS,VB_OLS] = Minn_prior_KOOP(alpha_bar,gamma,M,p,K); 
    Sigma_0 = cov(Y);
    sigma_OLS = diag(Sigma_0);
    A_OLS = zeros(numa,1);
    VA_OLS = eye(numa);
elseif prior == 4   
    % Or use uninformative values
    A_OLS = zeros(numa,1);
    B_OLS = zeros(K,1);
    VA_OLS = eye(numa);
    VB_OLS = eye(K);
    sigma_OLS = 0*ones(M,1);
end

% Get OLS estimates
beta_OLS=((x'*x)\(x'*y'));
bb1=beta_OLS(1,:);
bb2 = beta_OLS(2:end,:);
bb3 =[];
for i = 1:p
    temp = bb2((i-1)*M+1:i*M,:);
    bb3 = [bb3 ; temp(:)];
end
SIGMA_OLS = (y'-x*beta_OLS)'*(y'-x*beta_OLS)./(size(y,2)-M*p-1);

% Set some hyperparameters here (see page 831, end of section 4.1)
k_Q = 0.01;
k_S = 0.1;
k_W = 0.01;

% We need the sizes of some matrices as prior hyperparameters (see page
% 831 again, lines 2-3 and line 6)
sizeQ = K;   % Size of matrix Q
sizeW = M;   % Size of matrix W
sizeS = 1:M; % Size of matrix S

%-------- Now set prior means and variances (_prmean / _prvar)
% These are the Kalman filter initial conditions for the time-varying
% parameters B(t), A(t) and (log) SIGMA(t). These are the mean VAR
% coefficients, the lower-triangular VAR covariances and the diagonal
% log-volatilities, respectively 
% B_0 ~ N(B_OLS, 4Var(B_OLS))
B_0_prmean = B_OLS;
B_0_prvar = 4*VB_OLS;
iB_0_prvar = inv(B_0_prvar);
% A_0 ~ N(A_OLS, 4Var(A_OLS))
A_0_prmean = A_OLS;
A_0_prvar = 4*VA_OLS;
% log(sigma_0) ~ N(log(sigma_OLS),I_n)
sigma_prmean = sigma_OLS;
sigma_prvar = 4*eye(M);

% Note that for IW distribution I keep the _prmean/_prvar notation....
% Q is the covariance of B(t), S is the covariance of A(t) and W is the
% covariance of (log) SIGMA(t)
% Q ~ IW(k2_Q*size(subsample)*Var(B_OLS),size(subsample))
% dd=repmat((1./(1:p)),M^2,1);
% Q_prmean = ((k_Q)^2)*diag([ones(M,1) ; dd(:)]);%VB_OLS;
Q_prmean = ((k_Q)^2)*(1+sizeQ)*VB_OLS;
Q_prvar = (1 + sizeQ);

%Prior on variance of stochastic volatility
Sig2 = .1*ones(M,1);
alpha2 = 8;
beta2 = .001*ones(M,1);
h2 = log(rand(t,M) + 0.001);
Sg2 = 5*ones(t,M);

% S ~ IW(k2_S*(1+dimension(S)*Var(A_OLS),(1+dimension(S)))
S_prmean = cell(M-1,1);
S_prvar = zeros(M-1,1);
ind = 1;
for ii = 2:M
    % S is block diagonal as in Primiceri (2005)
    S_prmean{ii-1} = ((k_S)^2)*(1 + sizeS(ii-1))*VA_OLS(((ii-1)+(ii-3)*(ii-2)/2):ind,((ii-1)+(ii-3)*(ii-2)/2):ind);
    S_prvar(ii-1) = 1 + sizeS(ii-1);
    ind = ind + ii;
end

% Parameters of the 7 component mixture approximation to a log(chi^2)
% density:
q_s = [0.00730; 0.10556; 0.00002; 0.04395; 0.34001; 0.24566; 0.25750];     % probabilities
m_s = [-10.12999; -3.97281; -8.56686; 2.77786; 0.61942; 1.79518; -1.08819];% means
u2_s = [5.79596; 2.61369; 5.17950; 0.16735; 0.64009; 0.34023; 1.26261];    % variances


%========= INITIALIZE MATRICES:
% Specify covariance matrices for measurement and state equations
consQ = 0.0001;
consS = 0.0001;
consH = 0.01;
consW = 0.0001;
Ht = zeros(M,M,t);   % Initialize Htdraw, a draw from the VAR covariance matrix
for i = 1:t
    Ht(:,:,i) = consH*eye(M);
end
Qdraw = consQ*eye(K);   % Initialize Qdraw, a draw from the covariance matrix Q
Sdraw = consS*eye(numa);  % Initialize Sdraw, a draw from the covariance matrix S
Sblockdraw = cell(M-1,1); % ...and then get the blocks of this matrix (see Primiceri)
ijc = 1;
for jj=2:M
    Sblockdraw{jj-1} = Sdraw(((jj-1)+(jj-3)*(jj-2)/2):ijc,((jj-1)+(jj-3)*(jj-2)/2):ijc);
    ijc = ijc + jj;
end
Wdraw = consW*eye(M);    % Initialize Wdraw, a draw from the covariance matrix W
Btdraw = zeros(K,t);     % Initialize Btdraw, a draw of the mean VAR coefficients, B(t)
Btdrawc = zeros(K,t);
Atdraw = zeros(numa,t);  % Initialize Atdraw, a draw of the non 0 or 1 elements of A(t)
Sigtdraw = zeros(M,t);   % Initialize Sigtdraw, a draw of the log-diagonal of SIGMA(t)
sigt = kron(ones(t,1),0.01*eye(M));   % Matrix of the exponent of Sigtdraws (SIGMA(t))
statedraw = 5*ones(t,M);       % initialize the draw of the indicator variable 
                               % (of 7-component mixture of Normals approximation)
Zs = kron(ones(t,1),eye(M));
prw = zeros(numel(q_s),1);

% Storage matrices for posteriors and stuff
Bt_draws = zeros(nrep,K,t);
SIGMAvar_draws = zeros(nrep,t,M);
Ht_draws = zeros(nrep,M,M,t);
%----------------------------- END OF PRELIMINARIES ---------------------------

%====================================== START SAMPLING ========================================
%==============================================================================================
tic; % This is just a timer
disp('Number of iterations');

for irep = 1:nrep + nburn    % GIBBS iterations starts here
    % Print iterations
    if mod(irep,it_print) == 0
        disp(irep);toc;
    end
    % -----------------------------------------------------------------------------------------
    %   STEP I: Sample B from p(B|y,A,Sigma,V) (Drawing coefficient states, pp. 844-845)
    % -----------------------------------------------------------------------------------------
%     if prior == 4 || prior == 1
%         % Draw initial condition for B(t)
%         ZSZ = zeros(K,K);
%         ZSY = zeros(K,1);
%         for i = 1:t
%             zhat1 = Z((i-1)*M+1:i*M,:);       
%             yhat1 = y(:,i) - zhat1*Btdrawc(:,i);
%             gg = zhat1'/Ht(:,:,i);
%             ZSZ = ZSZ + gg*zhat1;
%             ZSY = ZSY + gg*yhat1;
%         end
%         beta_var = inv(iB_0_prvar + ZSZ);
%         beta_mean = beta_var*(iB_0_prvar*B_0_prmean + ZSY); %#ok<*MINV>   
%         B0draw = beta_mean + chol(beta_var)'*randn(K,1);
%     
%     
%         % 2. Update tau2_j from Inverse Gamma
%         a1 = 0.5;% + 1e-4;
%         a2 = 0.5*(B0draw.^2);% + 1e-7*[ones(M,1) ; kron((1./(1:p).^2)',ones(M*M,1))];
%         tau2 = 1./gamrnd(a1,1./a2) + 1e-10;   
%         tau2(tau2>=4) = 4;
%         % tau2(tau2<=1e-5) = 1e-10;   
%         D0 = diag(tau2);   
%         % D0(1:M,1:M) = 2*eye(M);
%         B_0_prvar = D0.*diag(diag(VB_OLS));
%         iB_0_prvar = inv(B_0_prvar);
%     
%         ya = zeros(M,t);
%         for i = 1:t
%             ya(:,i) = y(:,i) - Z((i-1)*M+1:i*M,:)*B0draw;   
%         end
%         
%         [Btdrawc,log_likB] = carter_kohn2(ya,Z,Ht,Qdraw,K,M,t,0*B_0_prmean,0*B_0_prvar);
%         Btdraw = Btdrawc + repmat(B0draw,1,t); 
%     
%         % Now draw the covariance of B(t) which is called Qdraw
%         Btemp = Btdraw(:,2:t)' - Btdraw(:,1:t-1)';
%         sse_2 = diag(Btemp'*Btemp);    
%         Q1 = 0.5*(t-1) + 8;
%         Q2 = 0.5*sse_2 + 0.0001;%.*[ones(M,1) ; kron((1./(1:p).^4)',ones(M*M,1))].*tau2;
%         Qdraw = diag(1./gamrnd(Q1,1./Q2));   
%         Qdraw(Qdraw>1e-3) = 1e-3;   
%     else
        % Btdrawc is a draw of the mean VAR coefficients, B(t)
        [Btdraw,log_lik] = carter_kohn2(y,Z,Ht,Qdraw,K,M,t,B_0_prmean,B_0_prvar);

        %=====| Draw Q, the covariance of B(t) (from iWishart)
        % Take the SSE in the state equation of B(t)
        Btemp = Btdraw(:,2:t)' - Btdraw(:,1:t-1)';
        sse_2 = zeros(K,K);
        for i = 1:t-1
            sse_2 = sse_2 + Btemp(i,:)'*Btemp(i,:);
        end
        
        % ...and subsequently draw Q, the covariance matrix of B(t)
        Qinv = inv(sse_2 + Q_prmean);
        Qinvdraw = wish(Qinv,t+Q_prvar);
        Qdraw = inv(Qinvdraw);  % this is a draw from Q
%     end
    %-------------------------------------------------------------------------------------------
    %   STEP II: Draw A(t) from p(At|y,B,Sigma,V) (Drawing coefficient states, p. 845)
    %-------------------------------------------------------------------------------------------
    % Substract from the data y(t), the mean Z x B(t)
    yhat = zeros(M,t);
    for i = 1:t
        yhat(:,i) = y(:,i) - Z((i-1)*M+1:i*M,:)*Btdraw(:,i);
    end
    
    % This part is more tricky, check Primiceri
    % Zc is a [M x M(M-1)/2] matrix defined in (A.2) page 845, Primiceri
    Zc = - yhat';
    sigma2temp = exp(h2);
    
    Atdraw = [];
    ind = 1;
    for ii = 2:M
        % Draw each block of A(t)
        [Atblockdraw,log_lik2a] = carter_kohn(yhat(ii,:),Zc(:,1:ii-1),sigma2temp(:,ii),...
            Sblockdraw{ii-1},sizeS(ii-1),1,t,A_0_prmean(((ii-1)+(ii-3)*(ii-2)/2):ind,:),A_0_prvar(((ii-1)+(ii-3)*(ii-2)/2):ind,((ii-1)+(ii-3)*(ii-2)/2):ind));
        Atdraw = [Atdraw ; Atblockdraw]; %#ok<AGROW> % Atdraw is the final matrix of draws of A(t)
        ind = ind + ii;
    end
    
    %=====| Draw S, the covariance of A(t) (from iWishart)
    % Take the SSE in the state equation of A(t)
    Attemp = Atdraw(:,2:t)' - Atdraw(:,1:t-1)';
    sse_2 = zeros(numa,numa);
    for i = 1:t-1
        sse_2 = sse_2 + Attemp(i,:)'*Attemp(i,:);
    end
    % ...and subsequently draw S, the covariance matrix of A(t) 
    ijc = 1;
    for jj=2:M
        Sinv = inv(sse_2(((jj-1)+(jj-3)*(jj-2)/2):ijc,((jj-1)+(jj-3)*(jj-2)/2):ijc) + S_prmean{jj-1});
        Sinvblockdraw = wish(Sinv,t+S_prvar(jj-1));
        Sblockdraw{jj-1} = inv(Sinvblockdraw); % this is a draw from S
        ijc = ijc + jj;
    end
    
    %------------------------------------------------------------------------------------------
    %   STEP III: Draw diagonal VAR covariance matrix log-SIGMA(t)
    %------------------------------------------------------------------------------------------
    % First create capAt, the lower-triangular matrix A(t) with ones on the
    % main diagonal. This is because the vector Atdraw has a draw of only the
    % non-zero and non-one elements of A(t) only.
    capAt = zeros(M*t,M);
    for i = 1:t
        capatemp = eye(M);
        aatemp = Atdraw(:,i);
        ic=1;
        for j = 2:M
            capatemp(j,1:j-1) = aatemp(ic:ic+j-2,1)';
            ic = ic + j - 1;
        end
        capAt((i-1)*M+1:i*M,:) = capatemp;
    end
    
    y2 = [];
    for i = 1:t
        ytemps = capAt((i-1)*M+1:i*M,:)*yhat(:,i);
        y2 = [y2  (ytemps.^2)]; %#ok<AGROW>
    end
    
    Ytilde = log(y2 + 1e-6)';
    for j=1:M
        [h2(:,j) , Sg2(:,j)] = SVRW2(Ytilde(:,j),h2(:,j),Sig2(j,1),sigma_prmean(j),sigma_prvar(j,j));
    end
    sigt = exp(.5*h2);

    e2 = h2(2:end,:) - h2(1:end-1,:);
    S_1 = alpha2 + t - p - 1;
    S_2 = beta2 + sum(e2.^2)';      
    Sidraw = gamrnd(S_1./2,2./S_2);
    Sig2 = 1./Sidraw;
    
    % Create the VAR covariance matrix H(t). It holds that:
    %           A(t) x H(t) x A(t)' = SIGMA(t) x SIGMA(t) '
    Ht = zeros(M,M,t);
    Htsd = zeros(M,M,t);
    for i = 1:t
        inva = inv(capAt((i-1)*M+1:i*M,:));
        stem = diag(sigt(i,:));
        Hsd = inva*stem;
        Hdraw = Hsd*Hsd';
        Ht(:,:,i) = Hdraw;  % H(t)
        Htsd(:,:,i) = Hsd;  % Cholesky of H(t)
    end
    
    %----------------------------SAVE AFTER-BURN-IN DRAWS AND IMPULSE RESPONSES -----------------
    if irep > nburn;
        Bt_draws(irep-nburn,:,:) = Btdraw;
        SIGMAvar_draws(irep-nburn,:,:) = exp(h2);
        Ht_draws(irep-nburn,:,:,:) = Ht;
        % ============| Extract impulse responses   
       
    end % END saving after burn-in results
end %END main Gibbs loop (for irep = 1:nrep+nburn)
%=============================GIBBS SAMPLER ENDS HERE==================================
Bt_postmean = squeeze(mean(Bt_draws,1));            % Posterior mean of B(t) (VAR regression coeff.)
Bt_postvar = squeeze(var(Bt_draws,1));              % Posterior variance of B(t) (VAR regression coeff.)
Ht_postmean = squeeze(mean(Ht_draws,1));
Sigt_postmean = squeeze(mean(SIGMAvar_draws,1));    % Posterior mean of SIGMA(t) (VAR variances)
Sigt_postvar = squeeze(var(SIGMAvar_draws,1));      % Posterior mean of SIGMA(t) (VAR variances)

clc;
toc;
close all;



% Plot posterior means
ticks=0:20:floor(t./11)*10;
ticklabels=yearlab(ticks+1);
Bt_mean = squeeze(mean(Bt_draws,1));
plot(Bt_mean')
xlim([1 t])
set(gca,'XTick',ticks)
set(gca,'XTickLabel',ticklabels)

