// Benchmark "Mult_8_8" written by ABC on Mon Sep  1 14:43:05 2025

module Mult_8_8(IN1, IN2, Out);
  input [7:0] IN1;
  input [7:0] IN2;
  output [15:0] Out;
  wire new_n33, new_n34, new_n35, new_n36, new_n37, new_n38, new_n39,
    new_n40, new_n41, new_n42, new_n43, new_n44, new_n45, new_n46, new_n47,
    new_n48, new_n49, new_n50, new_n51, new_n52, new_n53, new_n54, new_n55,
    new_n56, new_n57, new_n58, new_n59, new_n60, new_n61, new_n62, new_n63,
    new_n64, new_n65, new_n66, new_n67, new_n68, new_n69, new_n70, new_n71,
    new_n72, new_n73, new_n74, new_n75, new_n76, new_n77, new_n78, new_n79,
    new_n80, new_n81, new_n82, new_n83, new_n84, new_n85, new_n86, new_n87,
    new_n88, new_n89, new_n90, new_n91, new_n92, new_n93, new_n94, new_n95,
    new_n96, new_n97, new_n98, new_n99, new_n100, new_n101, new_n102,
    new_n103, new_n104, new_n105, new_n106, new_n107, new_n108, new_n109,
    new_n110, new_n111, new_n112, new_n113, new_n114, new_n115, new_n116,
    new_n117, new_n118, new_n119, new_n120, new_n121, new_n122, new_n123,
    new_n124, new_n125, new_n126, new_n127, new_n128, new_n129, new_n130,
    new_n131, new_n132, new_n133, new_n134, new_n135, new_n136, new_n137,
    new_n138, new_n139, new_n140, new_n141, new_n142, new_n143, new_n144,
    new_n145, new_n146, new_n147, new_n148, new_n149, new_n150, new_n151,
    new_n152, new_n153, new_n154, new_n155, new_n156, new_n157, new_n158,
    new_n159, new_n160, new_n161, new_n162, new_n163, new_n164, new_n165,
    new_n166, new_n167, new_n168, new_n169, new_n170, new_n171, new_n172,
    new_n173, new_n174, new_n175, new_n176, new_n177, new_n178, new_n179,
    new_n180, new_n181, new_n182, new_n183, new_n184, new_n185, new_n186,
    new_n187, new_n188, new_n189, new_n190, new_n191, new_n192, new_n193,
    new_n194, new_n195, new_n196, new_n197, new_n198, new_n199, new_n200,
    new_n201, new_n202, new_n203, new_n204, new_n205, new_n206, new_n207,
    new_n208, new_n209, new_n210, new_n211, new_n212, new_n213, new_n214,
    new_n215, new_n216, new_n217, new_n218, new_n219, new_n220, new_n221,
    new_n222, new_n223, new_n224, new_n225, new_n226, new_n227, new_n228,
    new_n229, new_n230, new_n231, new_n232, new_n233, new_n234, new_n235,
    new_n236, new_n237, new_n238, new_n239, new_n240, new_n241, new_n242,
    new_n246;
  assign new_n33 = IN1[3]  & IN2[5] ;
  assign new_n34 = IN1[1]  & IN2[7] ;
  assign new_n35 = IN1[2]  & IN2[6] ;
  assign new_n36 = ~new_n34 & ~new_n35;
  assign new_n37 = new_n34 & new_n35;
  assign new_n38 = ~new_n36 & ~new_n37;
  assign new_n39 = ~new_n33 & new_n38;
  assign new_n40 = new_n33 & ~new_n38;
  assign new_n41 = ~new_n39 & ~new_n40;
  assign new_n42 = IN1[6]  & IN2[2] ;
  assign new_n43 = IN1[4]  & IN2[4] ;
  assign new_n44 = IN1[5]  & IN2[3] ;
  assign new_n45 = ~new_n43 & ~new_n44;
  assign new_n46 = new_n42 & ~new_n45;
  assign new_n47 = ~new_n42 & new_n45;
  assign new_n48 = ~new_n46 & ~new_n47;
  assign new_n49 = ~new_n41 & new_n48;
  assign new_n50 = new_n41 & ~new_n48;
  assign new_n51 = ~new_n49 & ~new_n50;
  assign new_n52 = IN1[7]  & IN2[0] ;
  assign new_n53 = IN1[6]  & IN2[1] ;
  assign new_n54 = ~new_n52 & ~new_n53;
  assign new_n55 = IN1[4]  & IN2[3] ;
  assign new_n56 = IN1[3]  & IN2[4] ;
  assign new_n57 = ~new_n55 & ~new_n56;
  assign new_n58 = ~new_n54 & ~new_n57;
  assign new_n59 = IN1[7]  & IN2[1] ;
  assign new_n60 = new_n58 & new_n59;
  assign new_n61 = ~new_n58 & ~new_n59;
  assign new_n62 = ~new_n60 & ~new_n61;
  assign new_n63 = new_n51 & new_n62;
  assign new_n64 = ~new_n51 & ~new_n62;
  assign new_n65 = ~new_n63 & ~new_n64;
  assign new_n66 = new_n54 & new_n57;
  assign new_n67 = IN1[1]  & IN2[6] ;
  assign new_n68 = IN1[2]  & IN2[5] ;
  assign new_n69 = IN1[0]  & IN2[7] ;
  assign new_n70 = ~new_n67 & ~new_n68;
  assign new_n71 = ~new_n69 & new_n70;
  assign new_n72 = ~new_n58 & ~new_n66;
  assign new_n73 = ~new_n71 & new_n72;
  assign new_n74 = new_n65 & new_n73;
  assign new_n75 = ~new_n65 & ~new_n73;
  assign new_n76 = ~new_n74 & ~new_n75;
  assign new_n77 = ~new_n63 & ~new_n74;
  assign new_n78 = IN1[7]  & IN2[2] ;
  assign new_n79 = IN1[5]  & IN2[4] ;
  assign new_n80 = IN1[6]  & IN2[3] ;
  assign new_n81 = ~new_n79 & ~new_n80;
  assign new_n82 = new_n79 & new_n80;
  assign new_n83 = ~new_n81 & ~new_n82;
  assign new_n84 = ~new_n78 & new_n83;
  assign new_n85 = new_n78 & ~new_n83;
  assign new_n86 = ~new_n84 & ~new_n85;
  assign new_n87 = new_n49 & ~new_n86;
  assign new_n88 = ~new_n49 & new_n86;
  assign new_n89 = ~new_n87 & ~new_n88;
  assign new_n90 = IN1[4]  & IN2[5] ;
  assign new_n91 = IN1[2]  & IN2[7] ;
  assign new_n92 = IN1[3]  & IN2[6] ;
  assign new_n93 = ~new_n91 & ~new_n92;
  assign new_n94 = new_n91 & new_n92;
  assign new_n95 = ~new_n93 & ~new_n94;
  assign new_n96 = ~new_n90 & new_n95;
  assign new_n97 = new_n90 & ~new_n95;
  assign new_n98 = ~new_n96 & ~new_n97;
  assign new_n99 = ~new_n36 & ~new_n39;
  assign new_n100 = ~new_n46 & ~new_n99;
  assign new_n101 = ~new_n98 & ~new_n100;
  assign new_n102 = new_n98 & new_n100;
  assign new_n103 = ~new_n60 & ~new_n101;
  assign new_n104 = ~new_n102 & new_n103;
  assign new_n105 = new_n89 & new_n104;
  assign new_n106 = ~new_n89 & ~new_n104;
  assign new_n107 = ~new_n105 & ~new_n106;
  assign new_n108 = ~new_n77 & new_n107;
  assign new_n109 = new_n77 & ~new_n107;
  assign new_n110 = ~new_n108 & ~new_n109;
  assign new_n111 = IN1[5]  & IN2[5] ;
  assign new_n112 = IN1[3]  & IN2[7] ;
  assign new_n113 = IN1[4]  & IN2[6] ;
  assign new_n114 = ~new_n112 & ~new_n113;
  assign new_n115 = new_n112 & new_n113;
  assign new_n116 = ~new_n114 & ~new_n115;
  assign new_n117 = ~new_n111 & new_n116;
  assign new_n118 = new_n111 & ~new_n116;
  assign new_n119 = ~new_n117 & ~new_n118;
  assign new_n120 = ~new_n81 & ~new_n84;
  assign new_n121 = ~new_n93 & ~new_n96;
  assign new_n122 = ~new_n120 & ~new_n121;
  assign new_n123 = new_n120 & new_n121;
  assign new_n124 = ~new_n122 & ~new_n123;
  assign new_n125 = new_n119 & new_n124;
  assign new_n126 = ~new_n119 & ~new_n124;
  assign new_n127 = ~new_n125 & ~new_n126;
  assign new_n128 = IN1[6]  & IN2[4] ;
  assign new_n129 = IN1[7]  & IN2[3] ;
  assign new_n130 = ~new_n128 & new_n129;
  assign new_n131 = new_n128 & ~new_n129;
  assign new_n132 = ~new_n130 & ~new_n131;
  assign new_n133 = new_n101 & ~new_n132;
  assign new_n134 = ~new_n101 & new_n132;
  assign new_n135 = ~new_n133 & ~new_n134;
  assign new_n136 = new_n127 & new_n135;
  assign new_n137 = ~new_n127 & ~new_n135;
  assign new_n138 = ~new_n136 & ~new_n137;
  assign new_n139 = new_n87 & ~new_n138;
  assign new_n140 = ~new_n87 & new_n138;
  assign new_n141 = ~new_n139 & ~new_n140;
  assign new_n142 = ~new_n60 & ~new_n105;
  assign new_n143 = new_n141 & ~new_n142;
  assign new_n144 = ~new_n141 & new_n142;
  assign new_n145 = ~new_n143 & ~new_n144;
  assign new_n146 = new_n108 & new_n145;
  assign new_n147 = ~new_n108 & ~new_n145;
  assign new_n148 = ~new_n146 & ~new_n147;
  assign new_n149 = IN1[6]  & IN2[5] ;
  assign new_n150 = IN1[4]  & IN2[7] ;
  assign new_n151 = IN1[5]  & IN2[6] ;
  assign new_n152 = ~new_n150 & ~new_n151;
  assign new_n153 = new_n150 & new_n151;
  assign new_n154 = ~new_n152 & ~new_n153;
  assign new_n155 = ~new_n149 & new_n154;
  assign new_n156 = new_n149 & ~new_n154;
  assign new_n157 = ~new_n155 & ~new_n156;
  assign new_n158 = ~new_n122 & ~new_n125;
  assign new_n159 = ~new_n157 & new_n158;
  assign new_n160 = new_n157 & ~new_n158;
  assign new_n161 = ~new_n159 & ~new_n160;
  assign new_n162 = ~new_n114 & ~new_n117;
  assign new_n163 = IN1[7]  & IN2[4] ;
  assign new_n164 = ~new_n80 & new_n163;
  assign new_n165 = new_n162 & ~new_n164;
  assign new_n166 = ~new_n162 & new_n164;
  assign new_n167 = ~new_n165 & ~new_n166;
  assign new_n168 = new_n161 & new_n167;
  assign new_n169 = ~new_n161 & ~new_n167;
  assign new_n170 = ~new_n168 & ~new_n169;
  assign new_n171 = ~new_n134 & ~new_n136;
  assign new_n172 = ~new_n170 & new_n171;
  assign new_n173 = new_n170 & ~new_n171;
  assign new_n174 = ~new_n172 & ~new_n173;
  assign new_n175 = new_n139 & new_n174;
  assign new_n176 = ~new_n139 & ~new_n174;
  assign new_n177 = ~new_n175 & ~new_n176;
  assign new_n178 = ~new_n143 & ~new_n146;
  assign new_n179 = ~new_n177 & new_n178;
  assign new_n180 = new_n177 & ~new_n178;
  assign new_n181 = ~new_n179 & ~new_n180;
  assign new_n182 = IN1[7]  & IN2[5] ;
  assign new_n183 = IN1[5]  & IN2[7] ;
  assign new_n184 = IN1[6]  & IN2[6] ;
  assign new_n185 = ~new_n183 & ~new_n184;
  assign new_n186 = new_n183 & new_n184;
  assign new_n187 = ~new_n185 & ~new_n186;
  assign new_n188 = ~new_n182 & new_n187;
  assign new_n189 = new_n182 & ~new_n187;
  assign new_n190 = ~new_n188 & ~new_n189;
  assign new_n191 = ~new_n152 & ~new_n155;
  assign new_n192 = ~new_n190 & new_n191;
  assign new_n193 = new_n190 & ~new_n191;
  assign new_n194 = ~new_n192 & ~new_n193;
  assign new_n195 = new_n163 & ~new_n166;
  assign new_n196 = new_n194 & new_n195;
  assign new_n197 = ~new_n194 & ~new_n195;
  assign new_n198 = ~new_n196 & ~new_n197;
  assign new_n199 = ~new_n160 & ~new_n168;
  assign new_n200 = new_n198 & new_n199;
  assign new_n201 = ~new_n198 & ~new_n199;
  assign new_n202 = ~new_n200 & ~new_n201;
  assign new_n203 = new_n172 & new_n202;
  assign new_n204 = ~new_n172 & ~new_n202;
  assign new_n205 = ~new_n203 & ~new_n204;
  assign new_n206 = ~new_n175 & ~new_n180;
  assign new_n207 = new_n205 & ~new_n206;
  assign new_n208 = ~new_n205 & new_n206;
  assign new_n209 = ~new_n207 & ~new_n208;
  assign new_n210 = IN1[6]  & IN2[7] ;
  assign new_n211 = IN1[7]  & IN2[6] ;
  assign new_n212 = ~new_n210 & ~new_n211;
  assign new_n213 = new_n210 & new_n211;
  assign new_n214 = ~new_n212 & ~new_n213;
  assign new_n215 = ~new_n185 & ~new_n188;
  assign new_n216 = new_n214 & new_n215;
  assign new_n217 = ~new_n214 & ~new_n215;
  assign new_n218 = ~new_n216 & ~new_n217;
  assign new_n219 = ~new_n192 & ~new_n196;
  assign new_n220 = ~new_n218 & new_n219;
  assign new_n221 = new_n218 & ~new_n219;
  assign new_n222 = ~new_n220 & ~new_n221;
  assign new_n223 = new_n200 & new_n222;
  assign new_n224 = ~new_n200 & ~new_n222;
  assign new_n225 = ~new_n223 & ~new_n224;
  assign new_n226 = ~new_n203 & ~new_n207;
  assign new_n227 = ~new_n225 & new_n226;
  assign new_n228 = new_n225 & ~new_n226;
  assign new_n229 = ~new_n227 & ~new_n228;
  assign new_n230 = ~new_n216 & ~new_n221;
  assign new_n231 = IN1[7]  & IN2[7] ;
  assign new_n232 = ~new_n184 & new_n231;
  assign new_n233 = ~new_n230 & new_n232;
  assign new_n234 = new_n230 & ~new_n232;
  assign new_n235 = ~new_n233 & ~new_n234;
  assign new_n236 = ~new_n223 & ~new_n228;
  assign new_n237 = new_n235 & ~new_n236;
  assign new_n238 = ~new_n235 & new_n236;
  assign new_n239 = ~new_n237 & ~new_n238;
  assign new_n240 = ~new_n213 & ~new_n233;
  assign new_n241 = new_n237 | ~new_n240;
  assign new_n242 = 1'b0;
  assign new_n246 = 1'b1;
  assign Out[0]  = new_n242;
  assign Out[1]  = new_n242;
  assign Out[2]  = new_n242;
  assign Out[3]  = new_n242;
  assign Out[4]  = new_n246;
  assign Out[5]  = new_n246;
  assign Out[6]  = new_n246;
  assign Out[7]  = new_n246;
  assign Out[8]  = new_n76;
  assign Out[9]  = new_n110;
  assign Out[10]  = new_n148;
  assign Out[11]  = new_n181;
  assign Out[12]  = new_n209;
  assign Out[13]  = new_n229;
  assign Out[14]  = new_n239;
  assign Out[15]  = new_n241;
endmodule


