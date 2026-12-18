%% Template matching - SAD, SSD and NCC
clear; clc; close all;

I = [0 0 1 4 4 5;
     0 1 3 4 3 4;
     1 3 4 2 1 3;
     4 4 3 1 0 0;
     5 4 2 1 0 0;
     5 5 4 3 1 0];
T = [1 0 0;
     1 0 0;
     3 1 0];

%% no padding - only positions where the template fits, so 4x4 out
[SAD_v, SSD_v, NCC_v] = template_match(I, T);
disp('--- No padding (4x4), position = top left corner of window ---')
disp('SAD:'); disp(SAD_v)
disp('SSD:'); disp(SSD_v)
disp('NCC:'); disp(NCC_v)

%% replicate padding by 1 -> 6x6 out, one value per pixel
% I went with replicate not zeros, zero padding puts fake black pixels
% round the edge which messes up SAD/SSD and gives 0/0 in NCC
Ip = padarray(I, [1 1], 'replicate', 'both');
[SAD, SSD, NCC] = template_match(Ip, T);
disp('--- Replicate padding (6x6), window centred on each pixel ---')
disp('SAD:'); disp(SAD)
disp('SSD:'); disp(SSD)
disp('NCC:'); disp(NCC)

%% best match: smallest SAD/SSD, biggest NCC
[~, iS] = min(SAD(:));   [rS, cS] = ind2sub(size(SAD), iS);
[~, iQ] = min(SSD(:));   [rQ, cQ] = ind2sub(size(SSD), iQ);
[~, iN] = max(NCC(:));   [rN, cN] = ind2sub(size(NCC), iN);
fprintf('Best match: SAD (%d,%d) = %g | SSD (%d,%d) = %g | NCC (%d,%d) = %.4f\n', ...
        rS, cS, SAD(iS), rQ, cQ, SSD(iQ), rN, cN, NCC(iN));

%% compare with normxcorr2
ZNCC_builtin = normxcorr2(T, I);   % this one subtracts the mean first
fprintf('normxcorr2 peak = %.4f (1 would be a perfect match)\n', max(ZNCC_builtin(:)));

%% football video
% download from Moodle, put it in this folder and fix the names
videoFile    = 'football.mp4';   % can be an image too
templateFile = 'template.png';   % optional, otherwise you crop one
if isfile(videoFile)
    vr = VideoReader(videoFile);
    frame = readFrame(vr);        % first frame, set vr.CurrentTime for a different one
    G = double(rgb2gray(frame));
    if isfile(templateFile)
        Tm = double(im2gray(imread(templateFile)));
    else
        disp('Draw a box round the thing you want to find, then double click it');
        figure; imshow(frame); Tm = double(rgb2gray(imcrop));
    end
    [sad, ssd, ncc] = template_match(G, Tm);
    [~, a] = min(sad(:));  [ra, ca] = ind2sub(size(sad), a);
    [~, b] = min(ssd(:));  [rb, cb] = ind2sub(size(ssd), b);
    [~, d] = max(ncc(:));  [rd, cd] = ind2sub(size(ncc), d);
    [th, tw] = size(Tm);

    figure('Name','Template matching');
    imshow(frame); hold on;
    rectangle('Position',[ca ra tw th], 'EdgeColor','r', 'LineWidth',2);
    rectangle('Position',[cb rb tw th], 'EdgeColor','g', 'LineWidth',2);
    rectangle('Position',[cd rd tw th], 'EdgeColor','b', 'LineWidth',2);
    legend({'SAD','SSD','NCC'}); title('Best match for each method');
    figure; imagesc(ncc); colorbar; axis image; title('NCC map');
else
    warning('Could not find %s so skipped the football part', videoFile);
end

%% slides T over A (valid positions only)
% output(i,j) is for the window with its top left corner at A(i,j)
function [SAD, SSD, NCC] = template_match(A, T)
    A = double(A);  T = double(T);
    [th, tw] = size(T);
    r = size(A,1) - th + 1;  c = size(A,2) - tw + 1;
    SAD = zeros(r,c);  SSD = zeros(r,c);
    cross = zeros(r,c);  energy = zeros(r,c);
    % loop over template pixels instead of window positions, quicker
    for u = 1:th
        for v = 1:tw
            S = A(u:u+r-1, v:v+c-1);
            t = T(u,v);
            SAD    = SAD    + abs(S - t);
            SSD    = SSD    + (S - t).^2;
            cross  = cross  + S * t;
            energy = energy + S.^2;
        end
    end
    NCC = cross ./ sqrt(energy * sum(T(:).^2));   % sum(I*T) / sqrt(sum(I^2)*sum(T^2))
    NCC(energy == 0) = 0;                          % stops 0/0 on all zero windows
end
