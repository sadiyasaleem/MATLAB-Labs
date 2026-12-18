%% Bilinear interpolation lab
% part 1 - 2x2 -> 4x4 and check it matches the slide
% part 2 - "how many more solutions are possible?"
% part 3 - Lenna image from Moodle
%
% slide answer:
%   10 12 17 20
%   15 17 22 25
%   25 27 32 35
%   30 32 37 40
% I got this using the pixel centre mapping  x_src = (x_dst - 0.5)/s + 0.5
% (same one imresize uses), copying the edge values, and then rounding
% down - 12.5 becomes 12, 17.5 becomes 17 etc
clear; clc; close all;

A = [10 20;
     30 40];
s = 2;    % scale

target = [10 12 17 20;
          15 17 22 25;
          25 27 32 35;
          30 32 37 40];

%% part 1
B_exact = myBilinear(A, s, 'half', 'replicate');
B_floor = floor(B_exact);

disp('A:'); disp(A);
disp('Bilinear 4x4 (exact):'); disp(B_exact);
disp('Rounded down:'); disp(B_floor);

if isequal(B_floor, target)
    disp('Matches the slide');
else
    disp('Does not match the slide');
end

% check against imresize (needs image processing toolbox)
if exist('imresize', 'file')
    B_imresize = imresize(A, s, 'bilinear');
    disp('imresize(A,2,''bilinear'') ='); disp(B_imresize);
end

%% part 2 - other answers
% the 4x4 changes depending on
%  - how you map the new pixels back onto the old grid
%  - what you do at the edge (replicate or zeros)
%  - how you round (floor, round, ceil, or not at all)
% so there's more than one "right" answer

fprintf('\n----- Other possible answers -----\n');

S1 = myBilinear(A, s, 'half', 'replicate');
fprintf('\n1) pixel centre mapping, no rounding (imresize):\n'); disp(S1);

S2 = round(S1);
fprintf('2) pixel centre mapping, round:\n'); disp(S2);

S3 = ceil(S1);
fprintf('3) pixel centre mapping, ceil:\n'); disp(S3);

S4 = myBilinear(A, s, 'corner', 'replicate');
fprintf('4) corners lined up (corners of A stay in the corners):\n');
disp(round(S4, 2));

S5 = myBilinear(A, s, 'topleft', 'replicate');
fprintf('5) top left lined up, replicate edge:\n'); disp(S5);

S6 = myBilinear(A, s, 'topleft', 'zero');
fprintf('6) top left lined up, zero edge:\n'); disp(S6);

% interp2 should give the same as 4
[Xq, Yq] = meshgrid(linspace(1, 2, 4), linspace(1, 2, 4));
S_interp2 = interp2(A, Xq, Yq, 'linear');
fprintf('interp2 (should be the same as 4):\n'); disp(round(S_interp2, 2));

figure('Name', 'Bilinear 2x2 to 4x4');
subplot(2,4,1); imagesc(A, [0 40]); axis image; title('A (2x2)');
sols  = {B_floor, S1, S2, S4, S5, S6};
names = {'Slide (floor)', 'Pixel centre', 'Pixel centre, round', ...
         'Corners', 'Top left, replicate', 'Top left, zeros'};
for k = 1:numel(sols)
    subplot(2,4,k+1); imagesc(sols{k}, [0 40]); axis image; title(names{k});
end
colormap gray;

%% part 3 - Lenna
% download from Moodle and put it in this folder (change name if needed)
imgFile = 'lenna.png';

if ~isfile(imgFile)
    warning('Could not find %s - put the Lenna image in this folder', imgFile);
    return;
end

I = imread(imgFile);
fprintf('\nLenna size: %s\n', mat2str(size(I)));

% do each colour channel on its own (works for grey too)
I = double(I);
J = zeros(size(I,1)*s, size(I,2)*s, size(I,3));
tic;
for ch = 1:size(I,3)
    J(:,:,ch) = myBilinearFast(I(:,:,ch), s);
end
fprintf('Took %.3f s, new size %s\n', toc, mat2str(size(J)));
J = uint8(J);

% nearest neighbour to compare against
Jnn = uint8(I(ceil((1:size(I,1)*s)/s), ceil((1:size(I,2)*s)/s), :));

figure('Name', 'Lenna');
subplot(1,3,1); imshow(uint8(I)); title(sprintf('Original %dx%d', size(I,1), size(I,2)));
subplot(1,3,2); imshow(Jnn);      title('Nearest neighbour 2x');
subplot(1,3,3); imshow(J);        title('Bilinear 2x');

% zoom in so you can actually see the difference
r = round(size(J,1)*0.45) + (1:80);
c = round(size(J,2)*0.45) + (1:80);
figure('Name', 'Zoomed in');
subplot(1,2,1); imshow(Jnn(r,c,:)); title('Nearest neighbour (blocky)');
subplot(1,2,2); imshow(J(r,c,:));   title('Bilinear (smoother)');

if exist('imresize', 'file')
    Jref = imresize(uint8(I), s, 'bilinear');
    d = abs(double(Jref) - double(J));
    fprintf('Biggest difference from imresize: %d\n', max(d(:)));
end

imwrite(J, 'lenna_bilinear_2x.png');
disp('Saved lenna_bilinear_2x.png');

%% functions

% loop version, easier to follow for the small example
% mapping: 'half'    -> x_src = (x_dst - 0.5)/s + 0.5  (imresize)
%          'corner'  -> corners match up (interp2)
%          'topleft' -> x_src = (x_dst - 1)/s + 1
% border:  'replicate' or 'zero'
function B = myBilinear(A, s, mapping, border)
    [r, c] = size(A);
    R = r*s;  C = c*s;
    B = zeros(R, C);

    % pad by 1 so there's always a neighbour to use
    if strcmp(border, 'zero')
        P = zeros(r+2, c+2);  P(2:end-1, 2:end-1) = A;
    else
        P = A([1 1:r r], [1 1:c c]);
    end

    for i = 1:R
        for j = 1:C
            switch mapping
                case 'half'
                    y = (i - 0.5)/s + 0.5;   x = (j - 0.5)/s + 0.5;
                case 'corner'
                    y = 1 + (i-1)*(r-1)/(R-1);  x = 1 + (j-1)*(c-1)/(C-1);
                case 'topleft'
                    y = (i-1)/s + 1;         x = (j-1)/s + 1;
            end
            if strcmp(border, 'replicate')
                y = min(max(y, 1), r);   x = min(max(x, 1), c);
            end
            y = y + 1;  x = x + 1;      % because of the padding
            y0 = min(floor(y), r+1);  x0 = min(floor(x), c+1);
            dy = y - y0;              dx = x - x0;

            % weighted average of the 4 surrounding pixels
            B(i,j) = (1-dy)*(1-dx)*P(y0,  x0)   + (1-dy)*dx*P(y0,  x0+1) + ...
                     dy    *(1-dx)*P(y0+1,x0)   + dy    *dx*P(y0+1,x0+1);
        end
    end
end

% vectorised version for the actual image (pixel centre, replicate edge)
function B = myBilinearFast(A, s)
    [r, c] = size(A);
    y = ((1:r*s) - 0.5)/s + 0.5;   y = min(max(y, 1), r);
    x = ((1:c*s) - 0.5)/s + 0.5;   x = min(max(x, 1), c);
    y0 = min(floor(y), r-1);  dy = y - y0;
    x0 = min(floor(x), c-1);  dx = x - x0;
    dy = dy(:);    % make it a column
    B = (1-dy).*(1-dx).*A(y0,  x0)   + (1-dy).*dx.*A(y0,  x0+1) + ...
         dy   .*(1-dx).*A(y0+1,x0)   +  dy   .*dx.*A(y0+1,x0+1);
end
