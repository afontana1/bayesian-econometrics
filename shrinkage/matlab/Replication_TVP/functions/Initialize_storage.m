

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