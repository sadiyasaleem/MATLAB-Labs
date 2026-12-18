%% Lab - white and black top-hat
clear; clc;

% matrix from the slide + 3x3 square structuring element
I = [10 20 85 97 55;
     40 60 70 66 52;
      9 70 90 87 12;
     15 54 33 60 11;
      6 26 73 59  9];
S  = ones(3);
se = strel('arbitrary', S);

%% toolbox version
WTH_toolbox = imtophat(I, se);   % white top-hat = I - opening
BTH_toolbox = imbothat(I, se);   % black top-hat = closing - I

%% doing it by hand
% at the edges I just use the part of the 3x3 window that's inside the image
[r, c] = size(I);
E = zeros(r,c);  D = zeros(r,c);
for i = 1:r
    for j = 1:c
        w = I(max(i-1,1):min(i+1,r), max(j-1,1):min(j+1,c));
        E(i,j) = min(w(:));      % erosion
        D(i,j) = max(w(:));      % dilation
    end
end
Open  = local_filter(E, @max);   % opening: erode then dilate
Close = local_filter(D, @min);   % closing: dilate then erode
WTH_manual = I - Open;
BTH_manual = Close - I;

%% my answers worked out on paper
WTH_analytical = [ 0  0 33 45  3;
                  30 27 18 14  0;
                   0 37 57 54  0;
                   6 21  0 27  0;
                   0  0 47 33  0];
BTH_analytical = [50 40  0  0 42;
                  20  0 15 21 35;
                  61  0  0  0 75;
                  39  0 40  0 49;
                  48 28  0  1 51];

%% check they all agree
disp('White top-hat (toolbox):');    disp(WTH_toolbox)
disp('Black top-hat (toolbox):');    disp(BTH_toolbox)
fprintf('WTH manual vs toolbox:   %d\n', isequal(WTH_manual, WTH_toolbox));
fprintf('WTH by hand vs toolbox:  %d\n', isequal(WTH_analytical, WTH_toolbox));
fprintf('BTH manual vs toolbox:   %d\n', isequal(BTH_manual, BTH_toolbox));
fprintf('BTH by hand vs toolbox:  %d\n', isequal(BTH_analytical, BTH_toolbox));

% corners (top left, top right, bottom left, bottom right)
idx = sub2ind([r c], [1 1 r r], [1 c 1 c]);
T = table(["TL";"TR";"BL";"BR"], WTH_analytical(idx)', WTH_toolbox(idx)', ...
          BTH_analytical(idx)', BTH_toolbox(idx)', ...
    'VariableNames', {'Corner','WTH_analytical','WTH_matlab','BTH_analytical','BTH_matlab'});
disp(T)

%% helper - applies max/min over each 3x3 neighbourhood
function O = local_filter(A, fn)
    [r,c] = size(A); O = zeros(r,c);
    for i = 1:r
        for j = 1:c
            w = A(max(i-1,1):min(i+1,r), max(j-1,1):min(j+1,c));
            O(i,j) = fn(w(:));
        end
    end
end
