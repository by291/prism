// =============================================================================
// tests/unit/test_virtio_fs_ops.cpp — Share Parser, FUSE ABI & Core Ops Tests
// =============================================================================

#include "unit/virtio_fs_test_helpers.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "host/fs/fuse_abi_translate.hpp"
#include "host/fs/fuse_handle_table.hpp"
#include "host/fs/fuse_protocol.hpp"
#include "host/fs/fuse_server.hpp"
#include "host/fs/sandbox_inode_table.hpp"
#include "host/fs/share_config.hpp"

namespace prism {

namespace {

namespace fs = std::filesystem;

using test_virtio_fs::AppendCString;
using test_virtio_fs::AppendPod;
using test_virtio_fs::BuildFuseReq;
using test_virtio_fs::kTestDramBase;
using test_virtio_fs::kTestFsIrq;
using test_virtio_fs::ParseOutBody;
using test_virtio_fs::ParseOutHeader;
using test_virtio_fs::ReadHostFile;
using test_virtio_fs::TempDir;
using test_virtio_fs::WriteHostFile;

}  // namespace

TEST(VirtioFsTest, ShareOptionParserAndValidation) {
  TempDir d1("prism_fs_d1");
  TempDir d2("prism_fs_d2");

  // Default tag ("host") and rw mode.
  {
    auto res = ParseShareOption(d1.Str());
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value().host_path, d1.Str());
    EXPECT_EQ(res.Value().tag, "host");
    EXPECT_FALSE(res.Value().read_only);
  }

  // `<dir>:ro` keeps default tag "host".
  {
    auto res = ParseShareOption(d1.Str() + ":ro");
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value().tag, "host");
    EXPECT_TRUE(res.Value().read_only);
  }

  // `<dir>:<tag>` and `<dir>:<tag>:ro`.
  {
    auto res = ParseShareOption(d2.Str() + ":workspace:ro");
    ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    EXPECT_EQ(res.Value().tag, "workspace");
    EXPECT_TRUE(res.Value().read_only);
  }

  // Invalid specs: empty, bad 3rd field, >36-byte tag, slash in tag, >3 fields.
  EXPECT_FALSE(ParseShareOption("").IsOk());
  EXPECT_FALSE(ParseShareOption(":host").IsOk());
  EXPECT_FALSE(ParseShareOption(d1.Str() + ":tag:badmode").IsOk());
  EXPECT_FALSE(ParseShareOption(d1.Str() + ":" + std::string(37U, 'a')).IsOk());
  EXPECT_FALSE(ParseShareOption(d1.Str() + ":bad/tag").IsOk());
  EXPECT_FALSE(ParseShareOption(d1.Str() + ":a:ro:extra").IsOk());

  // Multi-share validation: unique tags OK, duplicate tags rejected, >4 rejected.
  ShareConfig c1{d1.Str(), "s1", false};
  ShareConfig c2{d2.Str(), "s2", true};
  EXPECT_TRUE(ValidateShareConfigs({c1, c2}).IsOk());

  ShareConfig dup{d2.Str(), "s1", false};
  EXPECT_FALSE(ValidateShareConfigs({c1, dup}).IsOk());

  std::vector<ShareConfig> five;
  for (uint32_t i = 0U; i < 5U; ++i) {
    five.push_back(ShareConfig{d1.Str(), "t" + std::to_string(i), false});
  }
  EXPECT_FALSE(ValidateShareConfigs(five).IsOk());

  // Non-existent path and regular file path must be rejected.
  EXPECT_FALSE(
      ValidateShareConfigs({ShareConfig{d1.Str() + "/does_not_exist", "x", false}}).IsOk());
  const fs::path regular_file = d1.Path() / "file.txt";
  WriteHostFile(regular_file, "hello");
  EXPECT_FALSE(ValidateShareConfigs({ShareConfig{regular_file.string(), "x", false}}).IsOk());
}

TEST(VirtioFsTest, FuseAbiTranslationMatchesLinuxValues) {
  EXPECT_EQ(fuse::HostErrnoToLinux(ENOENT), -2);
  EXPECT_EQ(fuse::HostErrnoToLinux(EACCES), -13);
  EXPECT_EQ(fuse::HostErrnoToLinux(EEXIST), -17);
  EXPECT_EQ(fuse::HostErrnoToLinux(ENOTDIR), -20);
  EXPECT_EQ(fuse::HostErrnoToLinux(EISDIR), -21);
  EXPECT_EQ(fuse::HostErrnoToLinux(EINVAL), -22);
  EXPECT_EQ(fuse::HostErrnoToLinux(EROFS), -30);
  EXPECT_EQ(fuse::HostErrnoToLinux(ENAMETOOLONG), -36);
  EXPECT_EQ(fuse::HostErrnoToLinux(ENOSYS), -38);
  EXPECT_EQ(fuse::HostErrnoToLinux(ENOTEMPTY), -39);
  EXPECT_EQ(fuse::HostErrnoToLinux(ELOOP), -40);
  EXPECT_EQ(fuse::HostErrnoToLinux(EOPNOTSUPP), -95);

  // `O_APPEND` must be stripped from host open flags while `O_NOFOLLOW | O_CLOEXEC`
  // are always enforced.
  const int host_rw = fuse::LinuxOpenFlagsToHost(
      fuse::kLinuxORdWr | fuse::kLinuxOAppend | fuse::kLinuxOCreat | fuse::kLinuxOTrunc,
      /*allow_create=*/true);
  EXPECT_NE(host_rw & O_RDWR, 0);
  EXPECT_NE(host_rw & O_CREAT, 0);
  EXPECT_NE(host_rw & O_TRUNC, 0);
  EXPECT_NE(host_rw & O_NOFOLLOW, 0);
  EXPECT_NE(host_rw & O_CLOEXEC, 0);
  EXPECT_EQ(host_rw & O_APPEND, 0);

  // Write detection helper for `:ro` checks.
  EXPECT_FALSE(fuse::LinuxOpenRequestsWrite(fuse::kLinuxORdOnly));
  EXPECT_TRUE(fuse::LinuxOpenRequestsWrite(fuse::kLinuxOWrOnly));
  EXPECT_TRUE(fuse::LinuxOpenRequestsWrite(fuse::kLinuxORdWr));
  EXPECT_TRUE(fuse::LinuxOpenRequestsWrite(fuse::kLinuxORdOnly | fuse::kLinuxOTrunc));
}

TEST(VirtioFsTest, FuseServerFullLifecycleReaddirPlusAndOpenUnlink) {
  TempDir share("prism_fs_srv");
  WriteHostFile(share.Path() / "seed.txt", "host-seed-data");

  auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false});
  ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
  FuseServer& srv = *srv_res.Value();

  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 65536U;

  // 1. FUSE_INIT negotiation.
  {
    fuse::FuseInitIn in{};
    in.major = 7U;
    in.minor = 39U;
    in.max_readahead = 262'144U;
    in.flags = fuse::kInitBigWrites | fuse::kInitDoReaddirplus | fuse::kInitReaddirplusAuto |
               fuse::kInitAtomicOTrunc | fuse::kInitMaxPages;
    std::vector<uint8_t> body;
    AppendPod(body, in);

    srv.HandleRequest(BuildFuseReq(fuse::kOpInit, 1U, 0U, body), out, kMaxOut);
    const auto hdr = ParseOutHeader(out);
    EXPECT_EQ(hdr.error, 0);
    EXPECT_EQ(hdr.unique, 1U);

    const auto init_out = ParseOutBody<fuse::FuseInitOut>(out);
    EXPECT_EQ(init_out.major, 7U);
    EXPECT_EQ(init_out.minor, 31U);
    EXPECT_EQ(init_out.max_write, fuse::kMaxWriteBytes);
    EXPECT_EQ(init_out.max_pages, fuse::kMaxPages);
    EXPECT_TRUE(srv.IsInitialized());
  }

  // 2. STATFS on root.
  {
    srv.HandleRequest(BuildFuseReq(fuse::kOpStatfs, 2U, fuse::kRootNodeId), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto stfs = ParseOutBody<fuse::FuseStatfsOut>(out);
    EXPECT_GT(stfs.st.bsize, 0U);
    EXPECT_EQ(stfs.st.namelen, 255U);
  }

  // 3. LOOKUP seed.txt + OPEN + READ + RELEASE.
  uint64_t seed_node = 0ULL;
  {
    std::vector<uint8_t> body;
    AppendCString(body, "seed.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 3U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto entry = ParseOutBody<fuse::FuseEntryOut>(out);
    seed_node = entry.nodeid;
    EXPECT_GT(seed_node, fuse::kRootNodeId);
    EXPECT_EQ(entry.attr.size, 14U);
    EXPECT_EQ(entry.attr.uid, 0U);
    EXPECT_EQ(entry.attr.gid, 0U);
  }

  {
    fuse::FuseOpenIn open_in{fuse::kLinuxORdOnly, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, open_in);
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpen, 4U, seed_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn read_in{};
    read_in.fh = fh;
    read_in.offset = 5U;
    read_in.size = 4U;
    body.clear();
    AppendPod(body, read_in);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 5U, seed_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const std::string data(reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
                           out.size() - sizeof(fuse::FuseOutHeader));
    EXPECT_EQ(data, "seed");

    fuse::FuseReleaseIn rel_in{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel_in);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 6U, seed_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(srv.OpenFileHandleCount(), 0U);
  }

  // 4. CREATE with `O_APPEND` flag -> WRITE at explicit offsets (proving macOS
  //    `pwrite` honors offset) + SETATTR (chmod, truncate, uid/gid no-op) + FSYNC.
  uint64_t created_node = 0ULL;
  uint64_t created_fh = 0ULL;
  {
    fuse::FuseCreateIn create_in{fuse::kLinuxORdWr | fuse::kLinuxOCreat | fuse::kLinuxOAppend,
                                 0644U, 0U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, create_in);
    AppendCString(body, "created.bin");
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 7U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    created_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
    created_fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;

    // Write "HELLO WORLD" at 0, then overwrite offset 6 with "PRISM" (must NOT append!).
    const auto write_at = [&](uint64_t unique, uint64_t off, std::string_view s) {
      fuse::FuseWriteIn w{};
      w.fh = created_fh;
      w.offset = off;
      w.size = static_cast<uint32_t>(s.size());
      std::vector<uint8_t> wb;
      AppendPod(wb, w);
      wb.insert(wb.end(), s.begin(), s.end());
      srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, unique, created_node, wb), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, 0);
      EXPECT_EQ(ParseOutBody<fuse::FuseWriteOut>(out).size, s.size());
    };
    write_at(8U, 0ULL, "HELLO WORLD");
    write_at(9U, 6ULL, "PRISM");
    EXPECT_EQ(ReadHostFile(share.Path() / "created.bin"), "HELLO PRISM");

    // SETATTR: truncate to 5, chmod 0600, uid/gid no-op.
    fuse::FuseSetattrIn sa{};
    sa.valid = fuse::kFattrFh | fuse::kFattrSize | fuse::kFattrMode | fuse::kFattrUid |
               fuse::kFattrGid | fuse::kFattrMtimeNow;
    sa.fh = created_fh;
    sa.size = 5ULL;
    sa.mode = 0600U;
    sa.uid = 0U;
    sa.gid = 0U;
    body.clear();
    AppendPod(body, sa);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 10U, created_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto attr_out = ParseOutBody<fuse::FuseAttrOut>(out);
    EXPECT_EQ(attr_out.attr.size, 5U);
    EXPECT_EQ(attr_out.attr.mode & 0777U, 0600U);
    EXPECT_EQ(ReadHostFile(share.Path() / "created.bin"), "HELLO");

    // Open-then-unlink POSIX semantics: unlink while `created_fh` stays open,
    // then still READ and GETATTR(FH) successfully.
    body.clear();
    AppendCString(body, "created.bin");
    srv.HandleRequest(BuildFuseReq(fuse::kOpUnlink, 11U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_FALSE(fs::exists(share.Path() / "created.bin"));

    fuse::FuseReadIn rd{};
    rd.fh = created_fh;
    rd.offset = 0ULL;
    rd.size = 16U;
    body.clear();
    AppendPod(body, rd);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 12U, created_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const std::string unlinked_data(
        reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
        out.size() - sizeof(fuse::FuseOutHeader));
    EXPECT_EQ(unlinked_data, "HELLO");

    fuse::FuseGetattrIn ga{fuse::kGetattrFh, 0U, created_fh};
    body.clear();
    AppendPod(body, ga);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 13U, created_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.size, 5U);

    fuse::FuseReleaseIn rel{created_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 14U, created_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
  }

  // 5. MKDIR, SYMLINK + READLINK, LINK, RENAME2 (`RENAME_NOREPLACE`), RMDIR.
  {
    fuse::FuseMkdirIn mk{0755U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, mk);
    AppendCString(body, "subdir");
    srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 15U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto sub_entry = ParseOutBody<fuse::FuseEntryOut>(out);
    const uint64_t sub_node = sub_entry.nodeid;
    EXPECT_NE(sub_node, created_node);
    EXPECT_TRUE(S_ISDIR(sub_entry.attr.mode));
    EXPECT_TRUE(fs::is_directory(share.Path() / "subdir"));

    // Symlink & Readlink.
    body.clear();
    AppendCString(body, "sym");
    AppendCString(body, "../seed.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpSymlink, 16U, sub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t sym_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    srv.HandleRequest(BuildFuseReq(fuse::kOpReadlink, 17U, sym_node), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const std::string target(
        reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
        out.size() - sizeof(fuse::FuseOutHeader));
    EXPECT_EQ(target, "../seed.txt");

    // Hard link `seed.txt` -> `subdir/seed_hardlink.txt`.
    fuse::FuseLinkIn link_in{seed_node};
    body.clear();
    AppendPod(body, link_in);
    AppendCString(body, "seed_hardlink.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLink, 18U, sub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ReadHostFile(share.Path() / "subdir" / "seed_hardlink.txt"), "host-seed-data");

    // RENAME2 with `RENAME_NOREPLACE` fails with `-EEXIST` when target exists.
    fuse::FuseRename2In r2{sub_node, fuse::kRenameNoReplace, 0U};
    body.clear();
    AppendPod(body, r2);
    AppendCString(body, "sym");
    AppendCString(body, "seed_hardlink.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename2, 19U, sub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEexist);

    // Normal RENAME moves `seed_hardlink.txt` -> `renamed.txt`.
    fuse::FuseRenameIn rn{sub_node};
    body.clear();
    AppendPod(body, rn);
    AppendCString(body, "seed_hardlink.txt");
    AppendCString(body, "renamed.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename, 20U, sub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_TRUE(fs::exists(share.Path() / "subdir" / "renamed.txt"));

    // Non-empty RMDIR returns `-ENOTEMPTY` (`-39`).
    body.clear();
    AppendCString(body, "subdir");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRmdir, 21U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnotempty);
  }

  // 6. OPENDIR + paginated READDIRPLUS (tight buffer fits 1 entry at a time) +
  //    FORGET eviction verifying zero leaked nlookup on truncated entries or `.`/`..`.
  {
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 22U, fuse::kRootNodeId), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t dfh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    uint64_t offset = 0ULL;
    std::vector<std::string> seen_names;
    std::vector<uint64_t> looked_up_nodes;

    while (true) {
      fuse::FuseReadIn rd{};
      rd.fh = dfh;
      rd.offset = offset;
      // Only 220 bytes: fits at most one `FuseDirentplus` (152 B + aligned name).
      rd.size = 220U;
      std::vector<uint8_t> body;
      AppendPod(body, rd);

      srv.HandleRequest(BuildFuseReq(fuse::kOpReaddirplus, 23U, fuse::kRootNodeId, body), out,
                        sizeof(fuse::FuseOutHeader) + 220U);
      EXPECT_EQ(ParseOutHeader(out).error, 0);

      const size_t payload_bytes = out.size() - sizeof(fuse::FuseOutHeader);
      if (payload_bytes == 0U) {
        break;
      }

      size_t pos = sizeof(fuse::FuseOutHeader);
      while (pos < out.size()) {
        fuse::FuseDirentplus dp{};
        std::memcpy(&dp, out.data() + pos, sizeof(dp));
        const std::string ename(reinterpret_cast<const char*>(out.data() + pos + sizeof(dp)),
                                dp.dirent.namelen);
        seen_names.push_back(ename);
        if (ename == "." || ename == "..") {
          EXPECT_EQ(dp.entry_out.nodeid, 0ULL);
        } else {
          EXPECT_GT(dp.entry_out.nodeid, fuse::kRootNodeId);
          looked_up_nodes.push_back(dp.entry_out.nodeid);
        }
        offset = dp.dirent.off;
        pos += fuse::DirentAlign(sizeof(dp) + dp.dirent.namelen);
      }
    }

    EXPECT_GE(seen_names.size(), 4U);  // `.`, `..`, `seed.txt`, `subdir`.
    EXPECT_EQ(looked_up_nodes.size(), 2U);

    fuse::FuseReleaseIn rel{dfh, 0U, 0U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 24U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    // FORGET produces zero reply bytes; root inode 1 is never evicted.
    fuse::FuseForgetIn fg{100ULL};
    body.clear();
    AppendPod(body, fg);
    srv.HandleRequest(BuildFuseReq(fuse::kOpForget, 25U, fuse::kRootNodeId, body), out, 0U);
    EXPECT_TRUE(out.empty());
    EXPECT_GE(srv.LiveInodeCount(), 1U);

    // BATCH_FORGET evicts `created_node` cleanly with zero reply bytes.
    const size_t before = srv.LiveInodeCount();
    fuse::FuseBatchForgetIn bfg{1U, 0U};
    fuse::FuseForgetOne one{created_node, 1ULL};
    body.clear();
    AppendPod(body, bfg);
    AppendPod(body, one);
    srv.HandleRequest(BuildFuseReq(fuse::kOpBatchForget, 26U, 0U, body), out, 0U);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(srv.LiveInodeCount(), before - 1U);
  }

  // 7. Unsupported xattr returns `-ENOSYS`.
  {
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetxattr, 27U, fuse::kRootNodeId), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnosys);
  }
}

TEST(VirtioFsTest, FuseServerRejectsPathTraversalSymlinkEscapeAndReadOnlyWrites) {
  TempDir outside("prism_fs_outside");
  TempDir share("prism_fs_sandbox");

  const fs::path secret_file = outside.Path() / "secret.txt";
  WriteHostFile(secret_file, "TOP_SECRET_HOST_DATA");
  WriteHostFile(share.Path() / "public.txt", "public-ok");

  // Plant host symlinks inside the share pointing outside `share`.
  ASSERT_EQ(::symlink(secret_file.c_str(), (share.Path() / "escape_file").c_str()), 0);
  ASSERT_EQ(::symlink(outside.Path().c_str(), (share.Path() / "escape_dir").c_str()), 0);

  auto rw_res = FuseServer::Create(ShareConfig{share.Str(), "host", false});
  ASSERT_TRUE(rw_res.IsOk());
  FuseServer& rw = *rw_res.Value();

  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 16384U;

  // 1. Path traversal names must be rejected with `-EINVAL`.
  for (const std::string_view bad : {"..", ".", "a/b", "/etc/passwd", ""}) {
    std::vector<uint8_t> body;
    AppendCString(body, bad);
    rw.HandleRequest(BuildFuseReq(fuse::kOpLookup, 1U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEinval) << "name=" << bad;
  }

  // 2. Host symlink to outside file is exposed as `S_IFLNK`, NEVER followed on OPEN.
  {
    std::vector<uint8_t> body;
    AppendCString(body, "escape_file");
    rw.HandleRequest(BuildFuseReq(fuse::kOpLookup, 2U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto entry = ParseOutBody<fuse::FuseEntryOut>(out);
    EXPECT_TRUE(S_ISLNK(entry.attr.mode));

    fuse::FuseOpenIn open_in{fuse::kLinuxORdOnly, 0U};
    body.clear();
    AppendPod(body, open_in);
    rw.HandleRequest(BuildFuseReq(fuse::kOpOpen, 3U, entry.nodeid, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEloop);
  }

  // 3. Host symlink to outside directory cannot be opened or traversed via LOOKUP.
  {
    std::vector<uint8_t> body;
    AppendCString(body, "escape_dir");
    rw.HandleRequest(BuildFuseReq(fuse::kOpLookup, 4U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    const auto entry = ParseOutBody<fuse::FuseEntryOut>(out);
    EXPECT_TRUE(S_ISLNK(entry.attr.mode));

    body.clear();
    AppendCString(body, "secret.txt");
    rw.HandleRequest(BuildFuseReq(fuse::kOpLookup, 5U, entry.nodeid, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnotdir);

    rw.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 6U, entry.nodeid), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnotdir);
  }

  // 4. Read-only (`:ro`) share allows reads and rejects all mutations with `-EROFS`.
  auto ro_res = FuseServer::Create(ShareConfig{share.Str(), "rohost", true});
  ASSERT_TRUE(ro_res.IsOk());
  FuseServer& ro = *ro_res.Value();

  uint64_t pub_node = 0ULL;
  {
    std::vector<uint8_t> body;
    AppendCString(body, "public.txt");
    ro.HandleRequest(BuildFuseReq(fuse::kOpLookup, 10U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    pub_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    // Read-only OPEN succeeds.
    fuse::FuseOpenIn open_ro{fuse::kLinuxORdOnly, 0U};
    body.clear();
    AppendPod(body, open_ro);
    ro.HandleRequest(BuildFuseReq(fuse::kOpOpen, 11U, pub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    // Write OPEN, ACCESS(W_OK), CREATE, MKDIR, UNLINK, SETATTR all return `-EROFS`.
    fuse::FuseOpenIn open_rw{fuse::kLinuxORdWr, 0U};
    body.clear();
    AppendPod(body, open_rw);
    ro.HandleRequest(BuildFuseReq(fuse::kOpOpen, 12U, pub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxErofs);

    fuse::FuseAccessIn acc_w{2U, 0U};
    body.clear();
    AppendPod(body, acc_w);
    ro.HandleRequest(BuildFuseReq(fuse::kOpAccess, 13U, pub_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxErofs);

    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    body.clear();
    AppendPod(body, cr);
    AppendCString(body, "blocked.txt");
    ro.HandleRequest(BuildFuseReq(fuse::kOpCreate, 14U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxErofs);

    fuse::FuseMkdirIn mk{0755U, 0U};
    body.clear();
    AppendPod(body, mk);
    AppendCString(body, "blocked_dir");
    ro.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 15U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxErofs);

    body.clear();
    AppendCString(body, "public.txt");
    ro.HandleRequest(BuildFuseReq(fuse::kOpUnlink, 16U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxErofs);
    EXPECT_TRUE(fs::exists(share.Path() / "public.txt"));
  }
}

TEST(FuseServerTest, SelfRenameAndSameInodeHardlinkRenamePreserveInodeAnchors) {
  TempDir share("prism_fs_self_rename");
  auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false});
  ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
  FuseServer& srv = *srv_res.Value();

  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 16384U;

  // Create regular file `a` with data "hello-a" and release its handle.
  uint64_t a_node = 0ULL;
  {
    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, cr);
    AppendCString(body, "a");
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 1U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    a_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;

    const std::string data = "hello-a";
    fuse::FuseWriteIn wi{};
    wi.fh = fh;
    wi.offset = 0ULL;
    wi.size = static_cast<uint32_t>(data.size());
    body.clear();
    AppendPod(body, wi);
    body.insert(body.end(), data.begin(), data.end());
    srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, 2U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 3U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
  }

  // Create directory `dir` and child `dir/inside.txt`.
  uint64_t dir_node = 0ULL;
  {
    fuse::FuseMkdirIn mk{0755U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, mk);
    AppendCString(body, "dir");
    srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 4U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    dir_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    body.clear();
    AppendPod(body, cr);
    AppendCString(body, "inside.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 5U, dir_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;
    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(
        BuildFuseReq(fuse::kOpRelease, 6U, ParseOutBody<fuse::FuseEntryOut>(out).nodeid, body), out,
        kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
  }

  // 1. Self-rename file (`mv a a`): GETATTR, OPEN+READ, and LOOKUP must keep `a_node` alive.
  {
    fuse::FuseRenameIn rn{fuse::kRootNodeId};
    std::vector<uint8_t> body;
    AppendPod(body, rn);
    AppendCString(body, "a");
    AppendCString(body, "a");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename, 7U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseGetattrIn ga{0U, 0U, 0ULL};
    body.clear();
    AppendPod(body, ga);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 8U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.size, 7U);

    fuse::FuseOpenIn oi{fuse::kLinuxORdOnly, 0U};
    body.clear();
    AppendPod(body, oi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpen, 9U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn ri{};
    ri.fh = fh;
    ri.offset = 0ULL;
    ri.size = 16U;
    body.clear();
    AppendPod(body, ri);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 10U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
                          out.size() - sizeof(fuse::FuseOutHeader)),
              "hello-a");

    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 11U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    body.clear();
    AppendCString(body, "a");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 12U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, a_node);
  }

  // 2. Self-rename directory (`mv dir dir`): GETATTR and LOOKUP must keep `dir_node` mapped.
  {
    fuse::FuseRenameIn rn{fuse::kRootNodeId};
    std::vector<uint8_t> body;
    AppendPod(body, rn);
    AppendCString(body, "dir");
    AppendCString(body, "dir");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename, 13U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseGetattrIn ga{0U, 0U, 0ULL};
    body.clear();
    AppendPod(body, ga);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 14U, dir_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_TRUE(S_ISDIR(ParseOutBody<fuse::FuseAttrOut>(out).attr.mode));

    body.clear();
    AppendCString(body, "dir");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 15U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, dir_node);

    body.clear();
    AppendCString(body, "inside.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 16U, dir_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
  }

  // 3. Hardlink same-inode rename (`ln a b; mv a b`): both links stay intact, and unlinking
  //    `b` afterwards leaves `a_node` anchored via `a`.
  {
    fuse::FuseLinkIn li{a_node};
    std::vector<uint8_t> body;
    AppendPod(body, li);
    AppendCString(body, "b");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLink, 17U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, a_node);

    fuse::FuseRenameIn rn{fuse::kRootNodeId};
    body.clear();
    AppendPod(body, rn);
    AppendCString(body, "a");
    AppendCString(body, "b");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename, 18U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_TRUE(fs::exists(share.Path() / "a"));
    EXPECT_TRUE(fs::exists(share.Path() / "b"));

    body.clear();
    AppendCString(body, "b");
    srv.HandleRequest(BuildFuseReq(fuse::kOpUnlink, 19U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseGetattrIn ga{0U, 0U, 0ULL};
    body.clear();
    AppendPod(body, ga);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 20U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseOpenIn oi{fuse::kLinuxORdOnly, 0U};
    body.clear();
    AppendPod(body, oi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpen, 21U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn ri{};
    ri.fh = fh;
    ri.offset = 0ULL;
    ri.size = 16U;
    body.clear();
    AppendPod(body, ri);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 22U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
                          out.size() - sizeof(fuse::FuseOutHeader)),
              "hello-a");

    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 23U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    body.clear();
    AppendCString(body, "a");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 24U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, a_node);
  }

  // 4. Atomic RENAME2 (`RENAME_NOREPLACE`) succeeds when target is absent and fails with `-EEXIST`
  //    on existing target or self-rename without overwriting either file.
  {
    fuse::FuseRename2In r2{fuse::kRootNodeId, fuse::kRenameNoReplace, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, r2);
    AppendCString(body, "a");
    AppendCString(body, "c");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename2, 25U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_TRUE(fs::exists(share.Path() / "c"));

    WriteHostFile(share.Path() / "existing_dst", "keep-me");
    body.clear();
    AppendPod(body, r2);
    AppendCString(body, "c");
    AppendCString(body, "existing_dst");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename2, 26U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEexist);
    EXPECT_EQ(ReadHostFile(share.Path() / "c"), "hello-a");
    EXPECT_EQ(ReadHostFile(share.Path() / "existing_dst"), "keep-me");

    body.clear();
    AppendPod(body, r2);
    AppendCString(body, "c");
    AppendCString(body, "c");
    srv.HandleRequest(BuildFuseReq(fuse::kOpRename2, 27U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEexist);
    EXPECT_EQ(ReadHostFile(share.Path() / "c"), "hello-a");
  }
}

TEST(FuseServerTest, FhNodeidMismatchRejectedAcrossAllHandleOpcodesAndDirGetattrFhWorks) {
  TempDir share("prism_fs_fh_binding");
  auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false});
  ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
  FuseServer& srv = *srv_res.Value();

  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 16384U;

  const auto create_and_write = [&](uint64_t unique_base, std::string_view name,
                                    std::string_view content, uint64_t& out_node,
                                    uint64_t& out_fh) {
    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, cr);
    AppendCString(body, name);
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, unique_base, fuse::kRootNodeId, body), out,
                      kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    out_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
    out_fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;

    fuse::FuseWriteIn wi{};
    wi.fh = out_fh;
    wi.offset = 0ULL;
    wi.size = static_cast<uint32_t>(content.size());
    body.clear();
    AppendPod(body, wi);
    body.insert(body.end(), content.begin(), content.end());
    srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, unique_base + 1U, out_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
  };

  uint64_t a_node = 0ULL;
  uint64_t a_fh = 0ULL;
  uint64_t b_node = 0ULL;
  uint64_t b_fh = 0ULL;
  create_and_write(1U, "a", "AAA", a_node, a_fh);
  create_and_write(10U, "b", "BBBBBB", b_node, b_fh);

  uint64_t d_node = 0ULL;
  uint64_t d_fh = 0ULL;
  {
    fuse::FuseMkdirIn mk{0755U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, mk);
    AppendCString(body, "d");
    srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 20U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    d_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 21U, d_node), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    d_fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;
  }

  // Using `a`'s `fh` against `b`'s `nodeid` must return `-EBADF` on every file handle opcode
  // without closing `a_fh` or mutating `b`.
  {
    fuse::FuseGetattrIn ga{fuse::kGetattrFh, 0U, a_fh};
    std::vector<uint8_t> body;
    AppendPod(body, ga);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 30U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseSetattrIn sa{};
    sa.valid = fuse::kFattrFh | fuse::kFattrSize | fuse::kFattrMode;
    sa.fh = a_fh;
    sa.size = 0ULL;
    sa.mode = 0600U;
    body.clear();
    AppendPod(body, sa);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 31U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);
    EXPECT_EQ(ReadHostFile(share.Path() / "a"), "AAA");
    EXPECT_EQ(ReadHostFile(share.Path() / "b"), "BBBBBB");

    fuse::FuseReadIn ri{};
    ri.fh = a_fh;
    ri.offset = 0ULL;
    ri.size = 8U;
    body.clear();
    AppendPod(body, ri);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 32U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseWriteIn wi{};
    wi.fh = a_fh;
    wi.offset = 0ULL;
    wi.size = 3U;
    body.clear();
    AppendPod(body, wi);
    body.insert(body.end(), {'X', 'X', 'X'});
    srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, 33U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);
    EXPECT_EQ(ReadHostFile(share.Path() / "a"), "AAA");
    EXPECT_EQ(ReadHostFile(share.Path() / "b"), "BBBBBB");

    fuse::FuseFlushIn fl{a_fh, 0U, 0ULL};
    body.clear();
    AppendPod(body, fl);
    srv.HandleRequest(BuildFuseReq(fuse::kOpFlush, 34U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseFsyncIn fs_in{a_fh, 0U, 0U};
    body.clear();
    AppendPod(body, fs_in);
    srv.HandleRequest(BuildFuseReq(fuse::kOpFsync, 35U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseReleaseIn rel{a_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 36U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);
    EXPECT_EQ(srv.OpenFileHandleCount(), 2U);

    // Confirm `a_fh` still reads `"AAA"` on `a_node` and `b`'s mode/size stayed intact.
    ri.fh = a_fh;
    ri.size = 8U;
    body.clear();
    AppendPod(body, ri);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 37U, a_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
                          out.size() - sizeof(fuse::FuseOutHeader)),
              "AAA");

    fuse::FuseGetattrIn ga_b{fuse::kGetattrFh, 0U, b_fh};
    body.clear();
    AppendPod(body, ga_b);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 38U, b_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.size, 6U);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.mode & 0777U, 0644U);
  }

  // Using `d`'s `dir_fh` against `root` must return `-EBADF` on READDIR/READDIRPLUS/FSYNCDIR/
  // RELEASEDIR/GETATTR(FH)/SETATTR(FH) without closing `d_fh`.
  {
    fuse::FuseReadIn rdi{};
    rdi.fh = d_fh;
    rdi.offset = 0ULL;
    rdi.size = 4096U;
    std::vector<uint8_t> body;
    AppendPod(body, rdi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReaddir, 40U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    srv.HandleRequest(BuildFuseReq(fuse::kOpReaddirplus, 41U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseFsyncIn fsd{d_fh, 0U, 0U};
    body.clear();
    AppendPod(body, fsd);
    srv.HandleRequest(BuildFuseReq(fuse::kOpFsyncdir, 42U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseGetattrIn ga_root{fuse::kGetattrFh, 0U, d_fh};
    body.clear();
    AppendPod(body, ga_root);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 43U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseSetattrIn sa_root{};
    sa_root.valid = fuse::kFattrFh | fuse::kFattrMtimeNow;
    sa_root.fh = d_fh;
    body.clear();
    AppendPod(body, sa_root);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 44U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseReleaseIn reld{d_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, reld);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 45U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);
    EXPECT_EQ(srv.OpenDirHandleCount(), 1U);
  }

  // Cross-type mismatches (`a_fh` on dir `d_node`, `d_fh` on file `a_node`) also return `-EBADF`.
  {
    fuse::FuseGetattrIn ga_cross1{fuse::kGetattrFh, 0U, a_fh};
    std::vector<uint8_t> body;
    AppendPod(body, ga_cross1);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 46U, d_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);

    fuse::FuseGetattrIn ga_cross2{fuse::kGetattrFh, 0U, d_fh};
    body.clear();
    AppendPod(body, ga_cross2);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 47U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEbadf);
  }

  // `FUSE_GETATTR` with `FUSE_GETATTR_FH` on `d` carrying `d`'s valid `dir_fh` must succeed
  // (preserving Linux `fstat(dir_fd)`), and matching RELEASE/RELEASEDIR clean up.
  {
    fuse::FuseGetattrIn ga_d{fuse::kGetattrFh, 0U, d_fh};
    std::vector<uint8_t> body;
    AppendPod(body, ga_d);
    srv.HandleRequest(BuildFuseReq(fuse::kOpGetattr, 50U, d_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_TRUE(S_ISDIR(ParseOutBody<fuse::FuseAttrOut>(out).attr.mode));

    fuse::FuseSetattrIn sa_d{};
    sa_d.valid = fuse::kFattrFh | fuse::kFattrMtimeNow;
    sa_d.fh = d_fh;
    body.clear();
    AppendPod(body, sa_d);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 51U, d_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseReleaseIn reld{d_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, reld);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 52U, d_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseReleaseIn rela{a_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rela);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 53U, a_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseReleaseIn relb{b_fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, relb);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 54U, b_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(srv.OpenFileHandleCount(), 0U);
    EXPECT_EQ(srv.OpenDirHandleCount(), 0U);
  }
}

TEST(FuseServerTest, ChmodOnZeroModeFileAndRootDotDotInoConfinement) {
  TempDir share("prism_fs_zero_chmod");
  auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false});
  ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
  FuseServer& srv = *srv_res.Value();

  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 16384U;

  // 1. Create file, write payload, chmod 0000, close fh, then chmod 0644 without fh.
  uint64_t node = 0ULL;
  {
    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, cr);
    AppendCString(body, "zero_mode.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 1U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;

    const std::string data = "recoverable";
    fuse::FuseWriteIn wi{};
    wi.fh = fh;
    wi.offset = 0ULL;
    wi.size = static_cast<uint32_t>(data.size());
    body.clear();
    AppendPod(body, wi);
    body.insert(body.end(), data.begin(), data.end());
    srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, 2U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);

    fuse::FuseSetattrIn sa_zero{};
    sa_zero.valid = fuse::kFattrFh | fuse::kFattrMode;
    sa_zero.fh = fh;
    sa_zero.mode = 0000U;
    body.clear();
    AppendPod(body, sa_zero);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 3U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.mode & 0777U, 0000U);

    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 4U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
  }

  // Without `fh`, path-based `chmod 0644` must succeed even though file mode is `0000`
  // (where opening `O_RDONLY` fails with `-EACCES`).
  if (::geteuid() != 0) {
    fuse::FuseOpenIn oi_denied{fuse::kLinuxORdOnly, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, oi_denied);
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpen, 50U, node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEacces);
  }

  {
    fuse::FuseSetattrIn sa_restore{};
    sa_restore.valid = fuse::kFattrMode;
    sa_restore.mode = 0644U;
    std::vector<uint8_t> body;
    AppendPod(body, sa_restore);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 5U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(ParseOutBody<fuse::FuseAttrOut>(out).attr.mode & 0777U, 0644U);

    fuse::FuseOpenIn oi{fuse::kLinuxORdOnly, 0U};
    body.clear();
    AppendPod(body, oi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpen, 6U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn ri{};
    ri.fh = fh;
    ri.offset = 0ULL;
    ri.size = 32U;
    body.clear();
    AppendPod(body, ri);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRead, 7U, node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(std::string(reinterpret_cast<const char*>(out.data() + sizeof(fuse::FuseOutHeader)),
                          out.size() - sizeof(fuse::FuseOutHeader)),
              "recoverable");

    fuse::FuseReleaseIn rel{fh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, rel);
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 8U, node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
  }

  // Path-based `chmod` on a symlink must fail with `-EOPNOTSUPP` without following it.
  {
    std::vector<uint8_t> body;
    AppendCString(body, "sym_target");
    AppendCString(body, "zero_mode.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpSymlink, 51U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t sym_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    fuse::FuseSetattrIn sa_sym{};
    sa_sym.valid = fuse::kFattrMode;
    sa_sym.mode = 0600U;
    body.clear();
    AppendPod(body, sa_sym);
    srv.HandleRequest(BuildFuseReq(fuse::kOpSetattr, 52U, sym_node, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEopnotsupp);
  }

  // 2. OPENDIR + READDIR/READDIRPLUS on `kRootNodeId` returns `ino == kRootNodeId` and
  //    `type == DT_DIR` for both `.` and `..` (no host parent inode leak).
  {
    srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 9U, fuse::kRootNodeId), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t dfh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn rdi{};
    rdi.fh = dfh;
    rdi.offset = 0ULL;
    rdi.size = 4096U;
    std::vector<uint8_t> body;
    AppendPod(body, rdi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReaddir, 10U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);

    bool saw_dot = false;
    bool saw_dotdot = false;
    size_t pos = sizeof(fuse::FuseOutHeader);
    while (pos < out.size()) {
      fuse::FuseDirent de{};
      std::memcpy(&de, out.data() + pos, sizeof(de));
      const std::string ename(reinterpret_cast<const char*>(out.data() + pos + sizeof(de)),
                              de.namelen);
      if (ename == ".") {
        saw_dot = true;
        EXPECT_EQ(de.ino, fuse::kRootNodeId);
        EXPECT_EQ(de.type, fuse::kLinuxDtDir);
      } else if (ename == "..") {
        saw_dotdot = true;
        EXPECT_EQ(de.ino, fuse::kRootNodeId);
        EXPECT_EQ(de.type, fuse::kLinuxDtDir);
      }
      pos += fuse::DirentAlign(sizeof(de) + de.namelen);
    }
    EXPECT_TRUE(saw_dot);
    EXPECT_TRUE(saw_dotdot);

    srv.HandleRequest(BuildFuseReq(fuse::kOpReaddirplus, 53U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);

    bool saw_plus_dot = false;
    bool saw_plus_dotdot = false;
    pos = sizeof(fuse::FuseOutHeader);
    while (pos < out.size()) {
      fuse::FuseDirentplus dp{};
      std::memcpy(&dp, out.data() + pos, sizeof(dp));
      const std::string ename(reinterpret_cast<const char*>(out.data() + pos + sizeof(dp)),
                              dp.dirent.namelen);
      if (ename == ".") {
        saw_plus_dot = true;
        EXPECT_EQ(dp.entry_out.nodeid, 0ULL);
        EXPECT_EQ(dp.dirent.ino, fuse::kRootNodeId);
        EXPECT_EQ(dp.dirent.type, fuse::kLinuxDtDir);
      } else if (ename == "..") {
        saw_plus_dotdot = true;
        EXPECT_EQ(dp.entry_out.nodeid, 0ULL);
        EXPECT_EQ(dp.dirent.ino, fuse::kRootNodeId);
        EXPECT_EQ(dp.dirent.type, fuse::kLinuxDtDir);
      }
      pos += fuse::DirentAlign(sizeof(dp) + dp.dirent.namelen);
    }
    EXPECT_TRUE(saw_plus_dot);
    EXPECT_TRUE(saw_plus_dotdot);

    fuse::FuseReleaseIn reld{dfh, 0U, 0U, 0U};
    body.clear();
    AppendPod(body, reld);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 11U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
  }
}

TEST(FuseServerTest, ResourceLimitsCapDirInodesLiveInodesSnapshotsAndPreventOrphans) {
  std::vector<uint8_t> out;
  constexpr size_t kMaxOut = 16384U;

  // 1. Cap `max_open_dir_inodes = 2`, `max_live_inodes = 4`, `max_total_dir_snapshot_bytes = 128`.
  {
    TempDir share("prism_fs_limits");
    FuseServerLimits limits{};
    limits.max_open_dir_inodes = 2U;
    limits.max_live_inodes = 4U;
    limits.max_total_dir_snapshot_bytes = 128U;

    auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false}, limits);
    ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
    FuseServer& srv = *srv_res.Value();
    EXPECT_EQ(srv.LiveInodeCount(), 1U);  // Root inode.

    // Two directories succeed (`open_dir_inodes_ == 2`, `LiveInodeCount == 3`).
    uint64_t d1_node = 0ULL;
    {
      fuse::FuseMkdirIn mk{0755U, 0U};
      std::vector<uint8_t> body;
      AppendPod(body, mk);
      AppendCString(body, "d1");
      srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 1U, fuse::kRootNodeId, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      d1_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

      body.clear();
      AppendPod(body, mk);
      AppendCString(body, "d2");
      srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 2U, fuse::kRootNodeId, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      EXPECT_EQ(srv.LiveInodeCount(), 3U);
    }

    // Creating a 3rd directory fails with `-EMFILE` and leaves NO orphaned dir on host.
    {
      fuse::FuseMkdirIn mk{0755U, 0U};
      std::vector<uint8_t> body;
      AppendPod(body, mk);
      AppendCString(body, "d3");
      srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 3U, fuse::kRootNodeId, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEmfile);
      EXPECT_FALSE(fs::exists(share.Path() / "d3"));
      EXPECT_EQ(srv.LiveInodeCount(), 3U);
    }

    // Creating one file fills `max_live_inodes` (`4`).
    uint64_t f1_node = 0ULL;
    uint64_t f1_fh = 0ULL;
    {
      fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
      std::vector<uint8_t> body;
      AppendPod(body, cr);
      AppendCString(body, "f1");
      srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 4U, fuse::kRootNodeId, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      f1_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
      f1_fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;
      EXPECT_EQ(srv.LiveInodeCount(), 4U);
    }

    // Creating past `max_live_inodes` fails with `-ENOMEM` and leaves NO orphaned host entries.
    {
      fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
      std::vector<uint8_t> body;
      AppendPod(body, cr);
      AppendCString(body, "f2_create");
      srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 5U, fuse::kRootNodeId, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnomem);
      EXPECT_FALSE(fs::exists(share.Path() / "f2_create"));

      fuse::FuseMknodIn mn{S_IFREG | 0644U, 0U, 0U, 0U};
      body.clear();
      AppendPod(body, mn);
      AppendCString(body, "f2_mknod");
      srv.HandleRequest(BuildFuseReq(fuse::kOpMknod, 6U, fuse::kRootNodeId, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnomem);
      EXPECT_FALSE(fs::exists(share.Path() / "f2_mknod"));

      body.clear();
      AppendCString(body, "f2_symlink");
      AppendCString(body, "f1");
      srv.HandleRequest(BuildFuseReq(fuse::kOpSymlink, 7U, fuse::kRootNodeId, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnomem);
      EXPECT_FALSE(fs::exists(share.Path() / "f2_symlink"));

      // Reusing an already-cached inode via `FUSE_CREATE` (without `O_EXCL`) or `FUSE_LINK`
      // does not consume a new inode slot and still succeeds at `max_live_inodes`.
      body.clear();
      AppendPod(body, cr);
      AppendCString(body, "f1");
      srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 16U, fuse::kRootNodeId, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, f1_node);
      const uint64_t f1_reopen_fh =
          ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;
      body.clear();
      AppendPod(body, fuse::FuseReleaseIn{f1_reopen_fh, 0U, 0U, 0U});
      srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 17U, f1_node, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, 0);

      body.clear();
      AppendPod(body, fuse::FuseLinkIn{f1_node});
      AppendCString(body, "f1_link");
      srv.HandleRequest(BuildFuseReq(fuse::kOpLink, 18U, fuse::kRootNodeId, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      EXPECT_EQ(ParseOutBody<fuse::FuseEntryOut>(out).nodeid, f1_node);
      EXPECT_TRUE(fs::exists(share.Path() / "f1_link"));

      body.clear();
      AppendCString(body, "f1_link");
      srv.HandleRequest(BuildFuseReq(fuse::kOpUnlink, 19U, fuse::kRootNodeId, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, 0);

      EXPECT_EQ(srv.LiveInodeCount(), 4U);
    }

    // Opening directories past `max_total_dir_snapshot_bytes = 128` returns `-ENOMEM` and
    // succeeds again after `RELEASEDIR`.
    {
      srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 8U, d1_node), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      const uint64_t dfh1 = ParseOutBody<fuse::FuseOpenOut>(out).fh;
      EXPECT_EQ(srv.OpenDirHandleCount(), 1U);

      srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 9U, d1_node), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEnomem);
      EXPECT_EQ(srv.OpenDirHandleCount(), 1U);

      fuse::FuseReleaseIn reld{dfh1, 0U, 0U, 0U};
      std::vector<uint8_t> body;
      AppendPod(body, reld);
      srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 10U, d1_node, body), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      EXPECT_EQ(srv.OpenDirHandleCount(), 0U);

      srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 11U, d1_node), out, kMaxOut);
      ASSERT_EQ(ParseOutHeader(out).error, 0);
      const uint64_t dfh2 = ParseOutBody<fuse::FuseOpenOut>(out).fh;

      body.clear();
      AppendPod(body, fuse::FuseReleaseIn{dfh2, 0U, 0U, 0U});
      srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 12U, d1_node, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, 0);
    }

    // `WRITE` with `offset > INT64_MAX` or `offset + size > INT64_MAX` returns `-EFBIG`.
    {
      fuse::FuseWriteIn wi{};
      wi.fh = f1_fh;
      wi.offset = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
      wi.size = 4U;
      std::vector<uint8_t> body;
      AppendPod(body, wi);
      body.insert(body.end(), {'t', 'e', 's', 't'});
      srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, 13U, f1_node, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEfbig);

      wi.offset = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - 1ULL;
      wi.size = 4U;
      body.clear();
      AppendPod(body, wi);
      body.insert(body.end(), {'t', 'e', 's', 't'});
      srv.HandleRequest(BuildFuseReq(fuse::kOpWrite, 14U, f1_node, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, -fuse::kLinuxEfbig);

      body.clear();
      AppendPod(body, fuse::FuseReleaseIn{f1_fh, 0U, 0U, 0U});
      srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 15U, f1_node, body), out, kMaxOut);
      EXPECT_EQ(ParseOutHeader(out).error, 0);
    }
  }

  // 2. `READDIRPLUS` when `max_open_dir_inodes` / `max_live_inodes` are saturated still emits
  //    all entries, falling back to `dp.entry_out.nodeid = 0` without leaking `nlookup`.
  {
    TempDir share("prism_fs_readdirplus_cap");
    FuseServerLimits limits{};
    limits.max_open_dir_inodes = 2U;
    limits.max_live_inodes = 4U;
    limits.max_total_dir_snapshot_bytes = 4096U;

    auto srv_res = FuseServer::Create(ShareConfig{share.Str(), "host", false}, limits);
    ASSERT_TRUE(srv_res.IsOk()) << srv_res.GetStatus().Message();
    FuseServer& srv = *srv_res.Value();

    fuse::FuseMkdirIn mk{0755U, 0U};
    std::vector<uint8_t> body;
    AppendPod(body, mk);
    AppendCString(body, "d1");
    srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 1U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t d1_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    body.clear();
    AppendPod(body, mk);
    AppendCString(body, "d2");
    srv.HandleRequest(BuildFuseReq(fuse::kOpMkdir, 2U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t d2_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;

    fuse::FuseCreateIn cr{fuse::kLinuxORdWr | fuse::kLinuxOCreat, 0644U, 0U, 0U};
    body.clear();
    AppendPod(body, cr);
    AppendCString(body, "f1");
    srv.HandleRequest(BuildFuseReq(fuse::kOpCreate, 3U, fuse::kRootNodeId, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t f1_node = ParseOutBody<fuse::FuseEntryOut>(out).nodeid;
    const uint64_t f1_fh = ParseOutBody<fuse::FuseOpenOut>(out, sizeof(fuse::FuseEntryOut)).fh;
    body.clear();
    AppendPod(body, fuse::FuseReleaseIn{f1_fh, 0U, 0U, 0U});
    srv.HandleRequest(BuildFuseReq(fuse::kOpRelease, 4U, f1_node, body), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    ASSERT_EQ(srv.LiveInodeCount(), 4U);

    // Plant uncached host-only entries after limits are saturated.
    WriteHostFile(share.Path() / "host_only.txt", "abc");
    ASSERT_TRUE(fs::create_directory(share.Path() / "host_only_dir"));

    srv.HandleRequest(BuildFuseReq(fuse::kOpOpendir, 5U, fuse::kRootNodeId), out, kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);
    const uint64_t root_fh = ParseOutBody<fuse::FuseOpenOut>(out).fh;

    fuse::FuseReadIn rdi{};
    rdi.fh = root_fh;
    rdi.offset = 0ULL;
    rdi.size = 8192U;
    body.clear();
    AppendPod(body, rdi);
    srv.HandleRequest(BuildFuseReq(fuse::kOpReaddirplus, 6U, fuse::kRootNodeId, body), out,
                      kMaxOut);
    ASSERT_EQ(ParseOutHeader(out).error, 0);

    bool saw_host_file = false;
    bool saw_host_dir = false;
    bool saw_f1 = false;
    bool saw_d1 = false;
    bool saw_d2 = false;
    size_t pos = sizeof(fuse::FuseOutHeader);
    while (pos < out.size()) {
      fuse::FuseDirentplus dp{};
      std::memcpy(&dp, out.data() + pos, sizeof(dp));
      const std::string ename(reinterpret_cast<const char*>(out.data() + pos + sizeof(dp)),
                              dp.dirent.namelen);
      if (ename == "host_only.txt") {
        saw_host_file = true;
        EXPECT_EQ(dp.entry_out.nodeid, 0ULL);
        EXPECT_NE(dp.dirent.ino, 0ULL);
      } else if (ename == "host_only_dir") {
        saw_host_dir = true;
        EXPECT_EQ(dp.entry_out.nodeid, 0ULL);
        EXPECT_NE(dp.dirent.ino, 0ULL);
      } else if (ename == "f1") {
        saw_f1 = true;
        EXPECT_EQ(dp.entry_out.nodeid, f1_node);
      } else if (ename == "d1") {
        saw_d1 = true;
        EXPECT_EQ(dp.entry_out.nodeid, d1_node);
      } else if (ename == "d2") {
        saw_d2 = true;
        EXPECT_EQ(dp.entry_out.nodeid, d2_node);
      }
      pos += fuse::DirentAlign(sizeof(dp) + dp.dirent.namelen);
    }

    EXPECT_TRUE(saw_host_file);
    EXPECT_TRUE(saw_host_dir);
    EXPECT_TRUE(saw_f1);
    EXPECT_TRUE(saw_d1);
    EXPECT_TRUE(saw_d2);
    EXPECT_EQ(srv.LiveInodeCount(), 4U);

    body.clear();
    AppendPod(body, fuse::FuseReleaseIn{root_fh, 0U, 0U, 0U});
    srv.HandleRequest(BuildFuseReq(fuse::kOpReleasedir, 7U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);

    // Forget `f1` (nlookup = 2: 1 from CREATE + 1 from READDIRPLUS) frees a live inode slot,
    // allowing lookup of `host_only.txt` afterwards.
    body.clear();
    AppendPod(body, fuse::FuseForgetIn{2ULL});
    srv.HandleRequest(BuildFuseReq(fuse::kOpForget, 8U, f1_node, body), out, 0U);
    EXPECT_EQ(srv.LiveInodeCount(), 3U);

    body.clear();
    AppendCString(body, "host_only.txt");
    srv.HandleRequest(BuildFuseReq(fuse::kOpLookup, 9U, fuse::kRootNodeId, body), out, kMaxOut);
    EXPECT_EQ(ParseOutHeader(out).error, 0);
    EXPECT_EQ(srv.LiveInodeCount(), 4U);
  }
}

TEST(VirtioFsTest, SandboxInodeTableChildIndexAndEvictionInvariants) {
  TempDir share("prism_fs_inode_tbl");
  WriteHostFile(share.Path() / "a.txt", "alpha");
  WriteHostFile(share.Path() / "b.txt", "beta");
  WriteHostFile(share.Path() / "x.txt", "xray");
  WriteHostFile(share.Path() / "y.txt", "yankee");
  WriteHostFile(share.Path() / "rep.txt", "original");
  ASSERT_TRUE(fs::create_directory(share.Path() / "sub"));

  const int root_fd = ::open(share.Str().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  ASSERT_GE(root_fd, 0);
  struct stat root_st{};
  ASSERT_EQ(::fstat(root_fd, &root_st), 0);

  SandboxInodeTable table(root_fd, HostInoKey{root_st.st_dev, root_st.st_ino}, FuseServerLimits{});
  EXPECT_EQ(table.LiveInodeCount(), 1U);
  EXPECT_EQ(table.ChildIndexSize(), 0U);
  EXPECT_EQ(table.OpenDirInodeCount(), 0U);

  // 1. Lookup files and a subdirectory: only non-dir entries populate `child_to_nodeid_`.
  fuse::FuseEntryOut a_out{};
  fuse::FuseEntryOut b_out{};
  fuse::FuseEntryOut sub_out{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "a.txt", a_out), 0);
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "b.txt", b_out), 0);
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "sub", sub_out), 0);
  EXPECT_EQ(table.LiveInodeCount(), 4U);
  EXPECT_EQ(table.ChildIndexSize(), 2U);
  EXPECT_EQ(table.OpenDirInodeCount(), 1U);

  // 2. Hardlink + O(1) `DetachChildLink`: detaching one link keeps the second anchor intact;
  //    detaching the final link clears both `links` and the `(dev, ino)` mapping.
  ASSERT_EQ(::linkat(table.RootFd(), "a.txt", table.RootFd(), "a_hl.txt", 0), 0);
  fuse::FuseEntryOut a_hl_out{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "a_hl.txt", a_hl_out), 0);
  EXPECT_EQ(a_hl_out.nodeid, a_out.nodeid);
  EXPECT_EQ(table.ChildIndexSize(), 3U);

  table.DetachChildLink(fuse::kRootNodeId, "a.txt");
  EXPECT_EQ(table.ChildIndexSize(), 2U);
  int resolved_fd = -1;
  std::string resolved_name;
  ASSERT_NE(table.Find(a_out.nodeid), nullptr);
  ASSERT_TRUE(table.ResolveNonDirAnchor(*table.Find(a_out.nodeid), resolved_fd, resolved_name));
  EXPECT_EQ(resolved_name, "a_hl.txt");

  table.DetachChildLink(fuse::kRootNodeId, "a_hl.txt");
  EXPECT_EQ(table.ChildIndexSize(), 1U);
  EXPECT_FALSE(table.ResolveNonDirAnchor(*table.Find(a_out.nodeid), resolved_fd, resolved_name));

  // 3. O(1) `MoveChildLink`: same-inode hardlink rename is a POSIX no-op preserving both
  //    anchors, whereas overwriting a distinct inode detaches the overwritten target.
  ASSERT_EQ(::linkat(table.RootFd(), "x.txt", table.RootFd(), "x_hl.txt", 0), 0);
  fuse::FuseEntryOut x_out{};
  fuse::FuseEntryOut x_hl_out{};
  fuse::FuseEntryOut y_out{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "x.txt", x_out), 0);
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "x_hl.txt", x_hl_out), 0);
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "y.txt", y_out), 0);
  EXPECT_EQ(x_out.nodeid, x_hl_out.nodeid);
  EXPECT_NE(x_out.nodeid, y_out.nodeid);
  const size_t idx_before_noop = table.ChildIndexSize();

  table.MoveChildLink(fuse::kRootNodeId, "x.txt", fuse::kRootNodeId, "x_hl.txt");
  EXPECT_EQ(table.ChildIndexSize(), idx_before_noop);
  EXPECT_EQ(table.Find(x_out.nodeid)->links.size(), 2U);

  table.MoveChildLink(fuse::kRootNodeId, "x.txt", fuse::kRootNodeId, "y.txt");
  EXPECT_EQ(table.ChildIndexSize(), idx_before_noop - 1U);
  EXPECT_TRUE(table.Find(y_out.nodeid)->links.empty());
  EXPECT_EQ(table.Find(x_out.nodeid)->links.size(), 2U);

  // 4. External host replacement (file->new file, then file->directory) cleans stale links.
  fuse::FuseEntryOut rep1{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "rep.txt", rep1), 0);
  const size_t idx_with_rep = table.ChildIndexSize();

  // Atomically replace `rep.txt` with a fresh host inode via `rename`.
  WriteHostFile(share.Path() / "rep_fresh.txt", "replacement");
  ASSERT_EQ(::renameat(table.RootFd(), "rep_fresh.txt", table.RootFd(), "rep.txt"), 0);

  fuse::FuseEntryOut rep2{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "rep.txt", rep2), 0);
  EXPECT_NE(rep2.nodeid, rep1.nodeid);
  EXPECT_TRUE(table.Find(rep1.nodeid)->links.empty());
  EXPECT_EQ(table.Find(rep2.nodeid)->links.size(), 1U);
  EXPECT_EQ(table.ChildIndexSize(), idx_with_rep);

  // Externally replace `rep.txt` with a directory.
  ASSERT_EQ(::unlinkat(table.RootFd(), "rep.txt", 0), 0);
  ASSERT_TRUE(fs::create_directory(share.Path() / "rep.txt"));
  fuse::FuseEntryOut rep_dir{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "rep.txt", rep_dir), 0);
  EXPECT_NE(rep_dir.nodeid, rep2.nodeid);
  EXPECT_TRUE(table.Find(rep_dir.nodeid)->is_dir);
  EXPECT_TRUE(table.Find(rep2.nodeid)->links.empty());
  EXPECT_EQ(table.ChildIndexSize(), idx_with_rep - 1U);

  // 5. `DecrementLookup` eviction removes remaining child index entries and closes dir fds.
  const size_t idx_before_evict = table.ChildIndexSize();
  table.DecrementLookup(b_out.nodeid, 1ULL);
  EXPECT_EQ(table.Find(b_out.nodeid), nullptr);
  EXPECT_EQ(table.ChildIndexSize(), idx_before_evict - 1U);

  const size_t open_dirs_before = table.OpenDirInodeCount();
  table.DecrementLookup(sub_out.nodeid, 1ULL);
  EXPECT_EQ(table.Find(sub_out.nodeid), nullptr);
  EXPECT_EQ(table.OpenDirInodeCount(), open_dirs_before - 1U);

  // 6. `Reset()` clears all non-root state while preserving `root_fd_`.
  table.Reset();
  EXPECT_EQ(table.LiveInodeCount(), 1U);
  EXPECT_EQ(table.ChildIndexSize(), 0U);
  EXPECT_EQ(table.OpenDirInodeCount(), 0U);
  EXPECT_GE(table.RootFd(), 0);
  fuse::FuseEntryOut post_reset_out{};
  ASSERT_EQ(table.LookupOrInsertChild(fuse::kRootNodeId, "b.txt", post_reset_out), 0);
  EXPECT_EQ(table.LiveInodeCount(), 2U);
  EXPECT_EQ(table.ChildIndexSize(), 1U);
}

TEST(VirtioFsTest, FuseHandleTableSlotReservationOwnershipAndResetGen) {
  TempDir tmp("prism_fs_htbl");
  const fs::path fpath = tmp.Path() / "sample.bin";
  WriteHostFile(fpath, "payload");

  auto open_sample_fd = [&]() -> int {
    const int fd = ::open(fpath.c_str(), O_RDONLY | O_CLOEXEC);
    EXPECT_GE(fd, 0);
    return fd;
  };

  FuseServerLimits limits{};
  limits.max_open_handles = 2U;
  limits.max_total_dir_snapshot_bytes = 256U;
  FuseHandleTable table(limits);

  // 1. RAII `HandleSlotReservation` enforces `max_open_handles` and rolls back on scope exit.
  {
    HandleSlotReservation r1;
    HandleSlotReservation r2;
    HandleSlotReservation r3;
    ASSERT_EQ(table.TryReserveSlot(r1), 0);
    ASSERT_EQ(table.TryReserveSlot(r2), 0);
    EXPECT_EQ(table.ReservedHandleCount(), 2U);
    EXPECT_EQ(table.TryReserveSlot(r3), -fuse::kLinuxEmfile);
    EXPECT_FALSE(r3.IsReserved());

    r2.Release();
    EXPECT_EQ(table.ReservedHandleCount(), 1U);
    EXPECT_EQ(table.TryReserveSlot(r3), 0);
    EXPECT_TRUE(r3.IsReserved());
  }
  EXPECT_EQ(table.ReservedHandleCount(), 0U);

  // 2. `(fh, nodeid)` validation rejects mismatches without closing or mutating handles,
  //    and `OwnedFd` keeps a pinned fd open even after `ReleaseFile`.
  {
    HandleSlotReservation slot;
    ASSERT_EQ(table.TryReserveSlot(slot), 0);
    const int raw_fd = open_sample_fd();
    const uint64_t fh = table.CommitFileHandle(slot, std::make_shared<OwnedFd>(raw_fd), 42ULL);
    EXPECT_FALSE(slot.IsReserved());
    EXPECT_EQ(table.OpenFileHandleCount(), 1U);

    EXPECT_EQ(table.GetFileFd(fh, 99ULL), nullptr);
    EXPECT_FALSE(table.HasFileHandle(fh, 99ULL));
    EXPECT_FALSE(table.ReleaseFile(fh, 99ULL));
    EXPECT_EQ(table.OpenFileHandleCount(), 1U);

    auto pinned = table.GetFileFd(fh, 42ULL);
    ASSERT_NE(pinned, nullptr);
    EXPECT_EQ(pinned->fd, raw_fd);
    EXPECT_TRUE(table.HasFileHandle(fh, 42ULL));
    EXPECT_NE(table.FindOpenFdForNode(42ULL), nullptr);

    ASSERT_TRUE(table.ReleaseFile(fh, 42ULL));
    EXPECT_EQ(table.OpenFileHandleCount(), 0U);
    EXPECT_EQ(table.GetFileFd(fh, 42ULL), nullptr);

    // Pinned `OwnedFd` remains open and usable until the last `shared_ptr` drops.
    struct stat st{};
    EXPECT_EQ(::fstat(pinned->fd, &st), 0);
    pinned.reset();
    errno = 0;
    EXPECT_EQ(::fcntl(raw_fd, F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
  }

  // 3. `Reset()` bumps `reset_gen_` without clobbering live reservations; stale
  //    `CommitDirHandle` fails with `-ESTALE` and releases its reserved slot.
  {
    HandleSlotReservation stale_slot;
    ASSERT_EQ(table.TryReserveSlot(stale_slot, /*require_dir_snapshot_headroom=*/true), 0);
    const uint64_t gen_before = table.ResetGen();

    table.Reset();
    EXPECT_EQ(table.ResetGen(), gen_before + 1ULL);
    EXPECT_EQ(table.ReservedHandleCount(), 1U);

    uint64_t out_fh = 999ULL;
    const int keep_fd = open_sample_fd();
    std::vector<DirSnapEntry> snap{DirSnapEntry{".", 1ULL, fuse::kLinuxDtDir}};
    EXPECT_EQ(table.CommitDirHandle(stale_slot, gen_before, std::make_shared<OwnedFd>(keep_fd),
                                    1ULL, std::move(snap), 64U, out_fh),
              -fuse::kLinuxEstale);
    EXPECT_EQ(out_fh, 0ULL);
    EXPECT_FALSE(stale_slot.IsReserved());
    EXPECT_EQ(table.ReservedHandleCount(), 0U);
    EXPECT_EQ(table.OpenDirHandleCount(), 0U);
    EXPECT_EQ(table.TotalDirSnapshotBytes(), 0U);
  }

  // 4. Snapshot budget enforcement and `(fh, nodeid)` validation on directory handles.
  {
    const uint64_t gen = table.ResetGen();
    HandleSlotReservation s1;
    ASSERT_EQ(table.TryReserveSlot(s1, /*require_dir_snapshot_headroom=*/true), 0);
    uint64_t dfh1 = 0ULL;
    ASSERT_EQ(table.CommitDirHandle(s1, gen, std::make_shared<OwnedFd>(open_sample_fd()), 7ULL,
                                    {DirSnapEntry{"a", 2ULL, fuse::kLinuxDtReg}}, 200U, dfh1),
              0);
    EXPECT_EQ(table.TotalDirSnapshotBytes(), 200U);
    EXPECT_EQ(table.GetDirSnapshot(dfh1, 8ULL), nullptr);
    EXPECT_EQ(table.GetDirFd(dfh1, 8ULL), nullptr);
    EXPECT_FALSE(table.ReleaseDir(dfh1, 8ULL));

    // Second commit overflows `max_total_dir_snapshot_bytes = 256` -> `-ENOMEM`.
    HandleSlotReservation s2;
    ASSERT_EQ(table.TryReserveSlot(s2, /*require_dir_snapshot_headroom=*/true), 0);
    uint64_t dfh2 = 0ULL;
    EXPECT_EQ(table.CommitDirHandle(s2, gen, std::make_shared<OwnedFd>(open_sample_fd()), 7ULL,
                                    {DirSnapEntry{"b", 3ULL, fuse::kLinuxDtReg}}, 100U, dfh2),
              -fuse::kLinuxEnomem);
    EXPECT_EQ(table.ReservedHandleCount(), 0U);
    EXPECT_EQ(table.TotalDirSnapshotBytes(), 200U);

    ASSERT_TRUE(table.ReleaseDir(dfh1, 7ULL));
    EXPECT_EQ(table.OpenDirHandleCount(), 0U);
    EXPECT_EQ(table.TotalDirSnapshotBytes(), 0U);
  }
}

}  // namespace prism
