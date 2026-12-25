"""COPY NAME: make a fake-device copy fail while the next cycle is prepared.

FAULT=KIND:N at run time fails every N-th preparation:
  command  no command buffer          encoder  no first encoder
  second   no later encoder           range    nano_range refuses at once
  late     nano_range encodes, then reports failure
The fake also requires, in every run: encoders closed before a command is
committed or freed, and no command in flight when nano_tree_run returns 1.
NAME open, nowait: a broken recovery, for the test of the test.
"""
import sys

root = sys.argv[1]


def sub(name, *pairs):
    path = f'{root}/{name}'
    s = open(path).read()
    for a, b in pairs:
        assert s.count(a) == 1, (name, s.count(a), a)
        s = s.replace(a, b)
    open(path, 'w').write(s)


broken = {
    'open': ('    cbnz w22,Ltree_fail\n    mov x0,x27\n    bl "_objc_msgSend$endEncoding"\nLtree_unopened:', '    cbnz w22,Ltree_fail\nLtree_unopened:'),
    'nowait': ('Ltree_unopened:\n    cbnz w22,Ltree_fail\n', 'Ltree_unopened:\n    cbnz w22,Ltree_fail\n    mov w0,#1\n    b Ltree_exit\n'),
}
if sys.argv[2] in broken:
    sub('src/aarch64/nano_tree.S', broken[sys.argv[2]])
else:
    assert sys.argv[2] in ('old', 'frozen', 'tree'), sys.argv[2]
sub('src/aarch64/nano_tree.S', ('    bl _nano_range\n', '    bl _faultRange\n'))
sub('src/aarch64/nano_generate.S', ('    bl _nano_tree_run\n', '    bl _faultTree\n'))
sub('bench/nano_mtp_only_test.m',
    ('@interface FakeBuffer :', '''// Preparing = between the commit of a tree cycle and the first wait for it.
static int flying,preparing,firing,faultEvery,opened,faults,attempts;
static const char *faultKind="";
static int fault(const char *kind){ if(!firing || strcmp(kind,faultKind)) return 0;firing=0;faults++;return 1; }
@interface FakeBuffer :'''),
    ('NSMutableArray *lines;int tree,head;', 'NSMutableArray *lines;int tree,head,open,sent;'),
    ('- (void)endEncoding { ', '- (void)endEncoding { require(cmd->open==1,"encoder closed twice");cmd->open=0;'),
    ('- (void)dealloc { alive--;', '- (void)dealloc { alive--;require(!open,"command freed with an open encoder");'),
    ('- (id)encoder:(NSString *)kind { ', '''- (id)encoder:(NSString *)kind {
    require(!open,"two open encoders");
    if(preparing && (fault(opened++?"second":"encoder"))) return nil;
    open=1;'''),
    ('- (void)commit {\n', '- (void)commit {\n    require(!open && !sent,"commit of an unfinished command");sent=1;flying++;if(tree) preparing=1;\n'),
    ('- (void)waitUntilCompleted { ', '- (void)waitUntilCompleted { preparing=0;firing=0;if(sent==1){ sent=2;flying--; } '),
    ('- (id)commandBufferWithUnretainedReferences { return [self commandBuffer]; }', '''- (id)commandBufferWithUnretainedReferences {
    if(preparing){ opened=0;firing=faultEvery && attempts++%faultEvery==0;if(fault("command")) return nil; }
    return [self commandBuffer];
}'''),
    ('int main(int argc,char **argv){\n', '''int faultRange(id<MTLComputeCommandEncoder> e,NanoRange *r){
    if(preparing && fault("range")) return 0;
    int ok=nano_range(e,r);
    return preparing && fault("late")?0:ok;
}
int faultTree(id<MTLCommandQueue> q,NanoRange *r,unsigned pos,unsigned cycles,unsigned flags){
    int before=flying,ok=nano_tree_run(q,r,pos,cycles,flags);
    require(!ok || flying<=before,"tree returned with its command in flight");
    preparing=0;
    return ok;
}
int main(int argc,char **argv){
    const char *f=getenv("FAULT");
    if(f){ char *n=strchr(f,':');require(n!=NULL,"FAULT=KIND:N");faultEvery=atoi(n+1);faultKind=strndup(f,n-f); }
'''),
    ('    fprintf(stderr,"alive', '    fprintf(stderr,"faults %d of %d preparations, in flight %d\\n",faults,attempts,flying);fprintf(stderr,"alive'))
