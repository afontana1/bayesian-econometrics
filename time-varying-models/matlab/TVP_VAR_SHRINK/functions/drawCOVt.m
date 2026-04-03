function [Atdraw,Sblockdraw] = drawCOVt(yhat,Z,Btdraw,h2,A_0,Sblockdraw,S_prmean,S_prvar,sizeS,p,T)

A_0_prmean = A_0.prmean;
A_0_prvar = A_0.prvar;
numa = p*(p-1)/2;

% This part is more tricky, check Primiceri  
% Zc is a [p x p(p-1)/2] matrix defined in (A.2) page 845, Primiceri
Zc = - yhat(:,:)';
sigma2temp = exp(h2);

Atdraw = [];
ind = 1;
for ii = 2:p
    % Draw each block of A(T)   
    [Atblockdraw,log_lik2a] = carter_kohn(yhat(ii,:),Zc(:,1:ii-1),sigma2temp(:,ii),...
        Sblockdraw{ii-1},sizeS(ii-1),1,T,A_0_prmean(((ii-1)+(ii-3)*(ii-2)/2):ind,:),A_0_prvar(((ii-1)+(ii-3)*(ii-2)/2):ind,((ii-1)+(ii-3)*(ii-2)/2):ind));
    Atdraw = [Atdraw ; Atblockdraw]; %#ok<AGROW> % Atdraw is the final matrix of draws of A(t)
    ind = ind + ii;
end

%=====| Draw S, the covariance of A(t) (from iWishart)
Attemp = Atdraw(:,2:T)' - Atdraw(:,1:T-1)';   
sse_2 = Attemp'*Attemp;
Sblockdraw = cell(p-1,1);
ijc = 1;
for jj=2:p
    Sinv = inv(sse_2(((jj-1)+(jj-3)*(jj-2)/2):ijc,((jj-1)+(jj-3)*(jj-2)/2):ijc) + S_prmean{jj-1});   
    Sinvblockdraw = wish(Sinv,T+S_prvar(jj-1));
    Sblockdraw{jj-1} = inv(Sinvblockdraw);
    ijc = ijc + jj;
end

