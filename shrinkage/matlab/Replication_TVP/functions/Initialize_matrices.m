% Parameters of the 7 component mixture approximation to a log(chi^2)
% density:
q_s = [0.00730; 0.10556; 0.00002; 0.04395; 0.34001; 0.24566; 0.25750];
m_s = [-10.12999; -3.97281; -8.56686; 2.77786; 0.61942; 1.79518; -1.08819];
u2_s = [5.79596; 2.61369; 5.17950; 0.16735; 0.64009; 0.34023; 1.26261];
offset = 1e-6;

%========= INITIALIZE MATRICES:
if sample ==1
lambda2 = 1;
tau2 = 2*ones(k,1);
Vb0_inv = inv(diag(tau2));
kappa2 = 1;
ksi2 = 2*ones(k,1);
Vomega_inv = inv(diag(ksi2));
omega = 0.2*ones(k,1);
end
smoothed_states = 0.01*ones(T,k);
XB = ( ( z .* smoothed_states) * omega ); 

if sample ==1
% Prior variance on init.cond. (b0) and state variance (omega) when NOT
% using the LASSO prior
Vb0_inv = inv(9*eye(k));
Vomega_inv = inv(0.0001*eye(k));

% Initialize matrices for stochastic volatility equation
consW = 0.01;
Wdraw = consW;  % This is the variance of the stochastic volatility
end
Sigtdraw = 0.1*ones(1,T);
sigtS = 0.2*ones(T,1);
statedrawS = 5*ones(T,1);
Zs = ones(T,1);
prwS = zeros(numel(q_s),1);

% Storage matrices for posteriors and stuff
storage_omega = zeros(k,nsave);
storage_tau2 = zeros(k,nsave);
storage_ksi2 = zeros(k,nsave);
storage_lambda = zeros(1,nsave);
storage_kappa = zeros(1,nsave);
storage_b0 = zeros(k,nsave);
storage_Bt = 0;
storage_St = 0;
storage_W = zeros(1,nsave);
y_foredraws = zeros(nsave,1);