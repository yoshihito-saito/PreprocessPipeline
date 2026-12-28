function publish_aster_sort_results(sessionFile, session, spikes, cell_metrics, preprocessAsterContinuity)
% Stage on the destination volume. The original session remains authoritative
% until both new results exist and the final atomic replacement succeeds.
base = fileparts(sessionFile);
prefix = fullfile(base,session.general.name);
targets = {[prefix,'.spikes.cellinfo.mat'], [prefix,'.cell_metrics.cellinfo.mat']};
staged = {[tempname(base),'.mat'], [tempname(base),'.mat'], [tempname(base),'.mat']};
cleanup = onCleanup(@() remove_staged(staged));
save(staged{1},'spikes','-v7.3');
save(staged{2},'cell_metrics','-v7.3');
hasContinuity = nargin >= 5 && ~isempty(preprocessAsterContinuity);
if hasContinuity
    receipt = jsondecode(preprocessAsterContinuity);
    verify_session_source(sessionFile,receipt.originalSHA256);
end
copyfile(sessionFile,staged{3});
save(staged{3},'session','-append');
if hasContinuity
    save(staged{3},'preprocessAsterContinuity','-append');
end

% Files.move without REPLACE_EXISTING refuses conflicts, including a result
% that appeared during processing. Only roll back files we actually moved.
published = 0;
try
    options = javaArray('java.nio.file.CopyOption',0);
    for i = 1:2
        java.nio.file.Files.move(java.io.File(staged{i}).toPath(), ...
            java.io.File(targets{i}).toPath(),options);
        published = i;
    end
    options = javaArray('java.nio.file.CopyOption',2);
    options(1) = java.nio.file.StandardCopyOption.ATOMIC_MOVE;
    options(2) = java.nio.file.StandardCopyOption.REPLACE_EXISTING;
    if hasContinuity
        verify_session_source(sessionFile,receipt.originalSHA256);
    end
    java.nio.file.Files.move(java.io.File(staged{3}).toPath(), ...
        java.io.File(sessionFile).toPath(),options);
catch failure
    for i = published:-1:1
        try
            java.nio.file.Files.deleteIfExists(java.io.File(targets{i}).toPath());
        catch rollback
            failure = addCause(failure,rollback);
        end
    end
    rethrow(failure)
end
end

function verify_session_source(path, expected)
fid = fopen(path,'rb');
assert(fid >= 0,'Cannot verify the original AsterSort session.');
closeFile = onCleanup(@() fclose(fid));
digest = java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes = fread(fid,262144,'*int8');
    if ~isempty(bytes), digest.update(bytes); end
end
assert(isempty(ferror(fid)),'Cannot read the original AsterSort session.');
actual = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
assert(strcmp(actual,expected),'The original session changed during native AsterSort import.');
end

function remove_staged(paths)
for i = 1:numel(paths)
    if isfile(paths{i}), delete(paths{i}); end
end
end
