%% HoG lab
% part 1 - 6x6 matrix: pad it (zeros and replicate), gradients, HoG
% part 2 - football video from Moodle, HoG for every frame
%
% from the slide:
%   gx = b * hx,  hx = [-1 0 1]
%   gy = b * hy,  hy = [-1 0 1]'
%   G     = sqrt(gx^2 + gy^2)
%   theta = atan(gy / gx)
%
% wrote the padding / filtering / HoG myself so no toolbox needed.
% extractHOGFeatures is only used at the end to compare, if you have it
clear; clc; close all;

%% part 1
A = [0 0 1 4 4 5;
     0 1 3 4 3 4;
     1 3 4 2 1 3;
     4 4 3 1 0 0;
     5 4 2 1 0 0;
     5 5 4 3 1 0];

disp('Original matrix A:'); disp(A);

% needs padding - the 3x3 window goes off the edge for border pixels,
% so add 1 pixel all the way round

% way 1: zeros
A_zero = zeroPad(A, 1);
disp('Zero padded (8x8):'); disp(A_zero);

% way 2: copy the edge values outwards
A_rep = replicatePad(A, 1);
disp('Replicate padded (8x8):'); disp(A_rep);

% (same as padarray(A,[1 1],0) and padarray(A,[1 1],'replicate'))

hx = [-1 0 1];
hy = hx';

pads  = {A_zero, A_rep};
names = {'Zero padding', 'Replicate padding'};

for p = 1:2
    P = pads{p};
    fprintf('\n----- %s -----\n', names{p});

    % gradients on the padded matrix then cut back to 6x6.
    % used filter2 (correlation) so gx = right pixel - left pixel.
    % conv2 flips the kernel - magnitudes stay the same but angles go +180
    gx = filter2(hx, P, 'valid');  gx = gx(2:end-1, :);
    gy = filter2(hy, P, 'valid');  gy = gy(:, 2:end-1);

    G     = sqrt(gx.^2 + gy.^2);
    theta = atan2d(gy, gx);       % -180 to 180
    theta = mod(theta, 180);      % HoG uses 0 to 180 (unsigned)

    disp('gx ='); disp(gx);
    disp('gy ='); disp(gy);
    disp('Magnitude G ='); disp(round(G, 3));
    disp('Angle theta (degrees) ='); disp(round(theta, 2));

    % 9 bins, 20 degrees each, votes weighted by magnitude.
    % split the 6x6 into four 3x3 cells -> 4*9 = 36 values
    nBins = 9; cellSz = 3;
    H = zeros(2, 2, nBins);
    for ci = 1:2
        for cj = 1:2
            r = (ci-1)*cellSz + (1:cellSz);
            c = (cj-1)*cellSz + (1:cellSz);
            H(ci, cj, :) = cellHistogram(G(r,c), theta(r,c), nBins);
        end
    end

    fprintf('\nCell histograms (bin centres 10,30,...,170):\n');
    for ci = 1:2
        for cj = 1:2
            fprintf('Cell (%d,%d): %s\n', ci, cj, mat2str(round(squeeze(H(ci,cj,:))',3)));
        end
    end

    % treat all 4 cells as one block and L2 normalise
    feat = reshape(permute(H, [3 2 1]), 1, []);   % 1x36
    feat = feat / sqrt(sum(feat.^2) + eps^2);
    fprintf('\nNormalised HoG feature (1x%d):\n', numel(feat));
    disp(round(feat, 4));

    % one histogram for the whole matrix just for the plot
    Hall = cellHistogram(G, theta, nBins);
    figure('Name', ['HoG - ' names{p}]);
    subplot(1,3,1); imagesc(A); axis image; colormap gray; colorbar;
    title('Matrix A');
    subplot(1,3,2); imagesc(G); axis image; colorbar; hold on;
    [X, Y] = meshgrid(1:6, 1:6);
    quiver(X, Y, gx, gy, 'r'); title(['Gradients - ' names{p}]);
    subplot(1,3,3); bar(10:20:170, Hall);
    xlabel('Angle (deg)'); ylabel('Votes');
    title('HoG of whole matrix');
end

%% part 2 - football video
% download it from Moodle, put it in this folder, fix the name if needed
videoFile = 'football.mp4';

if ~isfile(videoFile)
    warning('Could not find %s - put the video in this folder', videoFile);
    return;
end

v = VideoReader(videoFile);
nFramesEst = floor(v.Duration * v.FrameRate);
fprintf('\nVideo: %dx%d, %.2f fps, about %d frames\n', v.Width, v.Height, v.FrameRate, nFramesEst);

% resize all frames to the same size so every feature vector is the
% same length
targetSize = [120 160];   % rows, cols
cellSize   = 8;           % 8x8 cells
blockSize  = 2;           % 2x2 cells per block
nBins      = 9;

HoGFeatures = [];         % one row per frame
k = 0;
while hasFrame(v)
    frame = readFrame(v);
    k = k + 1;

    I = toGray(frame);
    I = imresizeNearest(I, targetSize);

    f = myHOG(I, cellSize, blockSize, nBins);

    if isempty(HoGFeatures)
        HoGFeatures = zeros(nFramesEst + 10, numel(f));   % preallocate
    end
    HoGFeatures(k, :) = f;

    if mod(k, 50) == 0, fprintf('frame %d done\n', k); end
end
HoGFeatures = HoGFeatures(1:k, :);
fprintf('Finished: %d frames, %d values per frame\n', k, size(HoGFeatures,2));

save('football_HoG_features.mat', 'HoGFeatures', 'cellSize', 'blockSize', 'nBins', 'targetSize');

% show the HoG on the first frame
v.CurrentTime = 0;
frame1 = readFrame(v);
I1 = imresizeNearest(toGray(frame1), targetSize);
figure('Name', 'Football frame 1 - HoG');
subplot(1,2,1); imshow(frame1); title('Frame 1');
subplot(1,2,2); imagesc(I1); colormap gray; axis image; hold on;
plotHOGGlyphs(I1, cellSize, nBins); title('My HoG');

% compare with matlab's version if the toolbox is there
if exist('extractHOGFeatures', 'file')
    [fBuiltIn, vis] = extractHOGFeatures(I1, 'CellSize', [cellSize cellSize]);
    figure('Name', 'extractHOGFeatures');
    imshow(I1); hold on; plot(vis); title('extractHOGFeatures');
    fprintf('Built-in HoG length = %d\n', numel(fBuiltIn));
end

%% functions
function P = zeroPad(A, n)
    P = zeros(size(A) + 2*n);
    P(n+1:end-n, n+1:end-n) = A;
end

function P = replicatePad(A, n)
    [r, c] = size(A);
    rows = [ones(1,n), 1:r, r*ones(1,n)];
    cols = [ones(1,n), 1:c, c*ones(1,n)];
    P = A(rows, cols);
end

% histogram for one cell, 0-180 degrees.
% each vote gets split between the two closest bins
function h = cellHistogram(G, theta, nBins)
    binW = 180 / nBins;
    h = zeros(1, nBins);
    for i = 1:numel(G)
        pos  = theta(i) / binW - 0.5;
        b0   = floor(pos);
        w1   = pos - b0;              % how much goes to the upper bin
        lo   = mod(b0,     nBins) + 1;
        hi   = mod(b0 + 1, nBins) + 1;
        h(lo) = h(lo) + G(i) * (1 - w1);
        h(hi) = h(hi) + G(i) * w1;
    end
end

% full HoG: pad, gradients, cell histograms, then overlapping
% blocks (move 1 cell at a time) normalised with L2-Hys
function f = myHOG(I, cellSize, blockSize, nBins)
    P  = replicatePad(I, 1);
    gx = P(2:end-1, 3:end) - P(2:end-1, 1:end-2);
    gy = P(3:end, 2:end-1) - P(1:end-2, 2:end-1);
    G  = sqrt(gx.^2 + gy.^2);
    th = mod(atan2d(gy, gx), 180);

    nCy = floor(size(I,1) / cellSize);
    nCx = floor(size(I,2) / cellSize);
    H = zeros(nCy, nCx, nBins);
    for cy = 1:nCy
        for cx = 1:nCx
            r = (cy-1)*cellSize + (1:cellSize);
            c = (cx-1)*cellSize + (1:cellSize);
            H(cy, cx, :) = cellHistogram(G(r,c), th(r,c), nBins);
        end
    end

    nBy = nCy - blockSize + 1;
    nBx = nCx - blockSize + 1;
    f = zeros(1, nBy * nBx * blockSize^2 * nBins);
    idx = 0;
    L = blockSize^2 * nBins;
    for by = 1:nBy
        for bx = 1:nBx
            blk = H(by:by+blockSize-1, bx:bx+blockSize-1, :);
            blk = blk(:)';
            blk = blk / sqrt(sum(blk.^2) + 1e-6);   % L2
            blk = min(blk, 0.2);                    % clip at 0.2
            blk = blk / sqrt(sum(blk.^2) + 1e-6);   % normalise again
            f(idx+1:idx+L) = blk;
            idx = idx + L;
        end
    end
end

function I = toGray(frame)
    frame = double(frame) / 255;
    if size(frame, 3) == 3
        I = 0.2989*frame(:,:,1) + 0.5870*frame(:,:,2) + 0.1140*frame(:,:,3);
    else
        I = frame;
    end
end

% simple nearest neighbour resize so I don't need imresize
function J = imresizeNearest(I, sz)
    r = max(1, min(size(I,1), round(linspace(1, size(I,1), sz(1)))));
    c = max(1, min(size(I,2), round(linspace(1, size(I,2), sz(2)))));
    J = I(r, c);
end

% draws a line for each bin in every cell, longer = stronger
function plotHOGGlyphs(I, cellSize, nBins)
    P  = replicatePad(I, 1);
    gx = P(2:end-1, 3:end) - P(2:end-1, 1:end-2);
    gy = P(3:end, 2:end-1) - P(1:end-2, 2:end-1);
    G  = sqrt(gx.^2 + gy.^2);
    th = mod(atan2d(gy, gx), 180);
    centres = (180/nBins) * ((1:nBins) - 0.5);
    for cy = 1:floor(size(I,1)/cellSize)
        for cx = 1:floor(size(I,2)/cellSize)
            r = (cy-1)*cellSize + (1:cellSize);
            c = (cx-1)*cellSize + (1:cellSize);
            h = cellHistogram(G(r,c), th(r,c), nBins);
            h = h / (max(h) + eps);
            x0 = mean(c); y0 = mean(r);
            for b = 1:nBins
                a = centres(b) + 90;   % edge is at 90 deg to the gradient
                L = h(b) * cellSize / 2;
                plot(x0 + [-1 1]*L*cosd(a), y0 - [-1 1]*L*sind(a), 'y-');
            end
        end
    end
end
