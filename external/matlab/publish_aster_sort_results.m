function publish_aster_sort_results(sessionFile, session, spikes, cell_metrics)
% Stage on the destination volume. The original session remains authoritative
% until both new results exist and the final atomic replacement succeeds.
base = fileparts(sessionFile);
prefix = fullfile(base,session.general.name);
targets = {[prefix,'.spikes.cellinfo.mat'], [prefix,'.cell_metrics.cellinfo.mat']};
staged = {[tempname(base),'.mat'], [tempname(base),'.mat'], [tempname(base),'.mat']};
cleanup = onCleanup(@() remove_staged(staged));
save(staged{1},'spikes','-v7.3');
save(staged{2},'cell_metrics','-v7.3');
copyfile(sessionFile,staged{3});
save(staged{3},'session','-append');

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

function remove_staged(paths)
for i = 1:numel(paths)
    if isfile(paths{i}), delete(paths{i}); end
end
end
