function [KSI_ALL,K_state] = create_KSI_ALPHA(N,G,K,KSI_option)


F = kron(eye(N),ones(G,G));
F(F==0)=-999;
KSI_2 = F(~tril(F));
KSI_2(KSI_2==-999)=0;


F = repmat(eye(G),N,N);
F(F==0)=-999;
KSI_3 = F(~tril(F));
KSI_3(KSI_3==-999)=0;

KSI_4 = [];
for i = 1:G
    for j = 1:G
        c = zeros(G,G);
        c(i,j) = 1;
        F = repmat(c,N,N);
        F(F==0)=-999;
        KSI_temp = F(~tril(F));
        KSI_temp(KSI_temp==-999)=0;
        KSI_4 = [KSI_4, KSI_temp];
    end
end

KSI_1 = [ones(K,1)];     % Common factor for ALL VAR coefficients, not intercepts


if KSI_option == 1  % Collapse to country-specific covariance matrix
    for i=1:N; z{i} = ones(G,G); end; 
    F = blkdiag(z{:});
    F(F==0)=-999;
    KSI_temp = F(~tril(F));
    KSI_temp(KSI_temp==-999)=0;
    % KSI_temp has all 1s in a single vector, now put them in matrix with
    % one column for each one
    nn = length(KSI_temp(KSI_temp==1));
    KSI_ALL = zeros(size(KSI_temp,1),nn);
    jj = [find(KSI_temp==1), (1:nn)'];
    for i = 1:nn
       KSI_ALL(jj(i,1),jj(i,2)) = 1; 
    end
elseif KSI_option == 2   % Extract factors as in CC09
    KSI_ALL = [KSI_1, KSI_2, KSI_3, KSI_4];
elseif KSI_option == 3
    KSI_ALL = eye(K);
end
K_state = size(KSI_ALL,2);